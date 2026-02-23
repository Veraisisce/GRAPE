import numpy as np
import torch
import torch.nn.functional as F
import pickle

from loguru import logger

from models.gnn_model import get_gnn
from models.prediction_model import MLPNet
from utils.plot_utils import plot_curve, plot_sample, plot_scatter_px
from utils.utils import build_optimizer, get_known_mask, mask_edge, gaussian_nll_loss, beta_nll_loss, objectview
from utils.learningrate_scheduler import LearningRateScheduler
from utils.stopping_criterion import StoppingCriterion
from utils.loss_history import EMALossTracker
from utils.adaptive_weighing import DynamicLossWeights, DynamicFeatureWeights


def train_gnn_mdi(data, args, log_path, device=torch.device('cpu')):
    model = get_gnn(data, args).to(device)
    if args.impute_hiddens == '':
        impute_hiddens = []
    else:
        impute_hiddens = list(map(int,args.impute_hiddens.split('_')))
    if args.concat_states:
        input_dim = args.node_dim * len(model.convs) * 2
    else:
        input_dim = args.node_dim * 2

    # Determine output dimension based on loss type
    loss_type = getattr(args, 'loss_type', 'mse')

    # Get class values per column if available (for CE loss)
    # This is populated by uci_data.py for categorical columns
    class_values_per_col = getattr(data, 'class_values_per_col', {})

    # Parse categorical columns
    # If 'auto' was used, the columns are already detected and stored in class_values_per_col
    categorical_cols_str = getattr(args, 'categorical_cols', None)
    if categorical_cols_str == 'auto':
        # Use the columns detected by load_data (stored in class_values_per_col)
        categorical_cols = set(class_values_per_col.keys())
    elif categorical_cols_str and categorical_cols_str != '':
        categorical_cols = set(map(int, categorical_cols_str.split('_')))
    else:
        categorical_cols = set()


    # Determine number of columns/features to impute
    n_columns = data.n_columns if hasattr(data, 'n_columns') else data.df_X.shape[1]
    output_head = getattr(args, 'output_head', 'single')
    multi_head = (output_head == 'multi') and n_columns > 1

    # Column names for logging/feature weights
    if hasattr(data, 'df_X'):
        col_names = [str(c) for c in data.df_X.columns]
    else:
        col_names = [str(i) for i in range(n_columns)]

    # Create impute models with different output dims for categorical vs numerical
    if multi_head:
        impute_models = []
        for col in range(n_columns):
            if col in categorical_cols and col in class_values_per_col:
                # Categorical column: output dim = number of classes (for CE loss)
                col_output_dim = len(class_values_per_col[col])
            elif loss_type in ('nll', 'beta_nll'):
                # Numerical column with NLL/Beta NLL loss: output dim = 2 (mean, log_var/log_kappa)
                col_output_dim = 2
            else:
                # Numerical column with MSE/RMSE loss: output dim = 1
                col_output_dim = 1
            impute_models.append(
                MLPNet(input_dim, col_output_dim,
                       hidden_layer_sizes=impute_hiddens,
                       hidden_activation=args.impute_activation,
                       dropout=args.dropout).to(device)
            )
    else:
        # Single head mode: use standard output dim (no categorical support)
        if loss_type in ('nll', 'beta_nll'):
            output_dim = 2
        else:
            output_dim = 1
        impute_models = [
            MLPNet(input_dim, output_dim,
                   hidden_layer_sizes=impute_hiddens,
                   hidden_activation=args.impute_activation,
                   dropout=args.dropout).to(device)
        ]

    if args.transfer_dir:
        load_path = './{}/test/{}/{}/'.format(args.domain,args.data,args.transfer_dir)
        logger.info("loading fron {} with {}".format(load_path,args.transfer_extra))
        model = torch.load(load_path+'model'+args.transfer_extra+'.pt',map_location=device)
        if multi_head:
            for col in range(n_columns):
                impute_models[col] = torch.load(load_path+f'impute_model_col{col}'+args.transfer_extra+'.pt',map_location=device)
        else:
            impute_models[0] = torch.load(load_path+'impute_model'+args.transfer_extra+'.pt',map_location=device)

    trainable_parameters = list(model.parameters())
    for impute_model in impute_models:
        trainable_parameters += list(impute_model.parameters())
    logger.info("total trainable_parameters: ",len(trainable_parameters))

    # build optimizer
    if getattr(args, 'dynamic_train', False):
        lr_shared = args.lr_shared if args.lr_shared is not None else args.lr
        lr_head = args.lr_head if args.lr_head is not None else args.lr
        param_groups = [{"params": model.parameters(), "lr": lr_shared}]
        for impute_model in impute_models:
            param_groups.append({"params": impute_model.parameters(), "lr": lr_head})
        opt = torch.optim.Adam(param_groups, weight_decay=args.weight_decay)
        scheduler = None
        if args.dynamic_lr_scheduler != 'none':
            if args.dynamic_lr_scheduler == 'plateau':
                scheduler = LearningRateScheduler(
                    opt,
                    scheduler_type='plateau',
                    factor=args.dynamic_lr_factor,
                    patience=args.dynamic_lr_patience,
                    min_lr=args.dynamic_lr_min,
                )
            elif args.dynamic_lr_scheduler == 'step':
                scheduler = LearningRateScheduler(
                    opt,
                    scheduler_type='step',
                    step_size=args.dynamic_lr_step,
                    gamma=args.dynamic_lr_factor,
                )
            elif args.dynamic_lr_scheduler == 'cosine':
                scheduler = LearningRateScheduler(
                    opt,
                    scheduler_type='cosine',
                    T_max=args.epochs,
                )
        stopper = None
        if getattr(args, 'dynamic_stop', False):
            if args.valid <= 0.0:
                logger.info("dynamic_stop enabled but valid=0; disabling early stop")
            else:
                stopper = StoppingCriterion(
                    mode='min',
                    patience=args.dynamic_stop_patience,
                    min_delta_factor=args.dynamic_stop_min_delta_factor,
                    stat_window=args.dynamic_stop_stat_window,
                    stat_threshold=args.dynamic_stop_stat_threshold,
                    use_relative_std=args.dynamic_stop_use_relative_std,
                    use_statistical=args.dynamic_stop_use_statistical,
                    use_patience=args.dynamic_stop_use_patience,
                )
        loss_weighter = DynamicLossWeights(
            {'continuous': 1.0, 'categorical': 1.0},
            cat_min=args.dynamic_cat_min,
            clamp=(args.dynamic_loss_clamp_min, args.dynamic_loss_clamp_max),
        )
        ema_tracker = EMALossTracker(alpha=args.dynamic_loss_ema_alpha)

        cont_col_names = [col_names[i] for i in range(n_columns) if i not in categorical_cols]
        if args.dynamic_feat_weights and cont_col_names:
            feature_weighter = DynamicFeatureWeights(
                {name: 1.0 for name in cont_col_names},
                ema_alpha=args.dynamic_feat_ema_alpha,
                clamp=(args.dynamic_feat_clamp_min, args.dynamic_feat_clamp_max),
            )
        else:
            feature_weighter = None
    else:
        scheduler, opt = build_optimizer(args, trainable_parameters)
        stopper = None
        loss_weighter = None
        ema_tracker = None
        feature_weighter = None

    # train
    Train_loss = []
    Train_cat_loss = []
    Train_num_loss = []
    Test_loss = []
    Test_l1 = []
    Lr = []

    x = data.x.clone().detach().to(device)
    if hasattr(args,'split_sample') and args.split_sample > 0.:
        if args.split_train:
            all_train_edge_index = data.lower_train_edge_index.clone().detach().to(device)
            all_train_edge_attr = data.lower_train_edge_attr.clone().detach().to(device)
            all_train_labels = data.lower_train_labels.clone().detach().to(device)
        else:
            all_train_edge_index = data.train_edge_index.clone().detach().to(device)
            all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
            all_train_labels = data.train_labels.clone().detach().to(device)
        if args.split_test:
            test_input_edge_index = data.higher_train_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.higher_train_edge_attr.clone().detach().to(device)
        else:
            test_input_edge_index = data.train_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.train_edge_attr.clone().detach().to(device)
        test_edge_index = data.higher_test_edge_index.clone().detach().to(device)
        test_edge_attr = data.higher_test_edge_attr.clone().detach().to(device)
        test_labels = data.higher_test_labels.clone().detach().to(device)
    else:
        all_train_edge_index = data.train_edge_index.clone().detach().to(device)
        all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
        all_train_labels = data.train_labels.clone().detach().to(device)
        test_input_edge_index = all_train_edge_index
        test_input_edge_attr = all_train_edge_attr
        test_edge_index = data.test_edge_index.clone().detach().to(device)
        test_edge_attr = data.test_edge_attr.clone().detach().to(device)
        test_labels = data.test_labels.clone().detach().to(device)

    # Load column indices for per-column plotting (both multi-head and single-head)
    all_train_edge_col_idx = data.train_edge_col_idx.clone().detach().to(device)
    test_edge_col_idx = data.test_edge_col_idx.clone().detach().to(device)

    if args.valid > 0.:
        valid_mask = get_known_mask(args.valid, int(all_train_edge_attr.shape[0] / 2)).to(device)
        logger.info("valid mask sum: ",torch.sum(valid_mask))
        train_labels = all_train_labels[~valid_mask]
        valid_labels = all_train_labels[valid_mask]
        double_valid_mask = torch.cat((valid_mask, valid_mask), dim=0)
        valid_edge_index, valid_edge_attr = mask_edge(all_train_edge_index, all_train_edge_attr, double_valid_mask, True)
        train_edge_index, train_edge_attr = mask_edge(all_train_edge_index, all_train_edge_attr, ~double_valid_mask, True)
        # Split column indices for per-column plotting
        train_edge_col_idx = all_train_edge_col_idx[~valid_mask]
        valid_edge_col_idx = all_train_edge_col_idx[valid_mask]
        logger.info("train edge num is {}, valid edge num is {}, test edge num is input {} output {}"\
                .format(
                train_edge_attr.shape[0], valid_edge_attr.shape[0],
                test_input_edge_attr.shape[0], test_edge_attr.shape[0]))
        # Initialize variables to avoid reference before assignment
        Valid_loss= []
        Valid_l1 = []
        best_valid_loss = np.inf
        best_valid_loss_epoch = 0
        best_valid_l1 = np.inf
        best_valid_l1_epoch = 0
    else:
        train_edge_index, train_edge_attr, train_labels =\
             all_train_edge_index, all_train_edge_attr, all_train_labels
        train_edge_col_idx = all_train_edge_col_idx
        logger.info("train edge num is {}, test edge num is input {}, output {}"\
                .format(
                train_edge_attr.shape[0],
                test_input_edge_attr.shape[0], test_edge_attr.shape[0]))
    if args.auto_known:
        args.known = float(all_train_labels.shape[0])/float(all_train_labels.shape[0]+test_labels.shape[0])
        logger.info("auto calculating known is {}/{} = {:.3g}".format(all_train_labels.shape[0],all_train_labels.shape[0]+test_labels.shape[0],args.known))
    obj = dict()
    obj['args'] = args
    obj['outputs'] = dict()
    for epoch in range(args.epochs):
        model.train()
        for impute_model in impute_models:
            impute_model.train()
        known_mask = get_known_mask(args.known, int(train_edge_attr.shape[0] / 2)).to(device)
        double_known_mask = torch.cat((known_mask, known_mask), dim=0)
        known_edge_index, known_edge_attr = mask_edge(train_edge_index, train_edge_attr, double_known_mask, True)

        opt.zero_grad()

        x_embd = model(x, known_edge_attr, known_edge_index)
        losses = []
        cat_losses = []
        num_losses = []
        cont_loss_by_col = {}
        cat_loss_tensors = []
        for col in range(n_columns if multi_head else 1):
            if multi_head:
                # Get mask for edges belonging to this column
                col_mask = (train_edge_col_idx == col)
                # Get indices for this column's edges in the first half (forward edges)
                col_indices = torch.where(col_mask)[0]

                # Get labels for this column
                label_train_col = train_labels[col_indices]

                # Get embeddings for the edges of this column
                # train_edge_index has shape [2, n_edges*2], first half is forward edges
                # Map col_indices to edge_index positions
                edge_start_nodes = train_edge_index[0, col_indices]
                edge_end_nodes = train_edge_index[1, col_indices]

                pred_col = impute_models[col]([x_embd[edge_start_nodes], x_embd[edge_end_nodes]])
                # pred_col shape: [n_edges_for_col, output_dim]

                # Check if this is a categorical column
                is_categorical = col in categorical_cols and col in class_values_per_col

                if is_categorical:
                    # For categorical: keep full output for CE loss
                    pred_train_col = pred_col
                elif pred_col.shape[1] == 1:
                    pred_train_col = pred_col[:, 0]
                else:
                    pred_train_col = pred_col  # Keep full output for NLL loss
            else:
                label_train_col = train_labels
                pred_col = impute_models[0]([x_embd[train_edge_index[0]], x_embd[train_edge_index[1]]])
                is_categorical = False
                if output_dim == 1:
                    pred_train_col = pred_col[:int(train_edge_attr.shape[0] / 2), 0]
                else:
                    pred_train_col = pred_col[:int(train_edge_attr.shape[0] / 2)]

            # Compute loss based on column type and loss_type
            # Categorical columns ALWAYS use CE loss regardless of multi_head or loss_type
            if is_categorical:
                # CE loss for categorical columns
                loss_col = F.cross_entropy(pred_train_col, label_train_col.long())
                cat_losses.append(loss_col.item())
                cat_loss_tensors.append(loss_col)
            elif loss_type == 'nll':
                loss_col = gaussian_nll_loss(pred_train_col, label_train_col)
                num_losses.append(loss_col.item())
                cont_loss_by_col[col_names[col]] = loss_col
            elif loss_type == 'beta_nll':
                loss_col = beta_nll_loss(pred_train_col, label_train_col)
                num_losses.append(loss_col.item())
                cont_loss_by_col[col_names[col]] = loss_col
            else:  # mse or rmse
                loss_col = F.mse_loss(pred_train_col, label_train_col)
                num_losses.append(loss_col.item())
                cont_loss_by_col[col_names[col]] = loss_col
            losses.append(loss_col)

        if getattr(args, 'dynamic_train', False):
            if cont_loss_by_col:
                feat_weights = feature_weighter.feat_weights if feature_weighter else {
                    k: 1.0 for k in cont_loss_by_col
                }
                cont_loss = sum(feat_weights[k] * cont_loss_by_col[k] for k in cont_loss_by_col)
            else:
                feat_weights = {}
                cont_loss = torch.tensor(0.0, device=device)

            cat_loss = (
                torch.stack(cat_loss_tensors).mean()
                if cat_loss_tensors
                else torch.tensor(0.0, device=device)
            )
            loss_result = {'continuous_loss': cont_loss_by_col, 'categorical_loss': cat_loss}

            if args.dynamic_loss_ema and ema_tracker is not None:
                ema_tracker.update({'continuous': cont_loss, 'categorical': cat_loss})
                loss_weighter.update(ema_tracker.deltas(), ema_tracker.losses())

            loss = loss_weighter.total(feat_weights, loss_result)
        else:
            loss = sum(losses) / (n_columns if multi_head else 1)

        loss.backward()

        grad_info = {}
        avg_grad = 0.0
        if feature_weighter is not None and multi_head:
            for col in range(n_columns):
                col_name = col_names[col]
                for name, param in impute_models[col].named_parameters():
                    if param.grad is not None:
                        grad_info[f"Out.{col_name}.{name}"] = param.grad.norm().item()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_info[f"shared.{name}"] = param.grad.norm().item()
            if grad_info:
                avg_grad = sum(grad_info.values()) / len(grad_info)

        opt.step()
        train_loss = loss.item()
        train_cat_loss = np.mean(cat_losses) if cat_losses else 0.0
        train_num_loss = np.mean(num_losses) if num_losses else 0.0

        if feature_weighter is not None and epoch > 0 and epoch % args.dynamic_log_every == 0:
            feature_weighter.update_cont_weights(grad_info)

        if scheduler is not None:
            if getattr(args, 'dynamic_train', False) and args.dynamic_lr_scheduler == 'plateau' and args.valid > 0.0:
                scheduler.step(valid_loss if args.valid > 0.0 else train_loss)
            else:
                scheduler.step(epoch)
        for param_group in opt.param_groups:
            Lr.append(param_group['lr'])

        model.eval()
        for impute_model in impute_models:
            impute_model.eval()
        with torch.no_grad():
            if args.valid > 0.:
                x_embd = model(x, train_edge_attr, train_edge_index)
                valid_loss_list = []
                valid_l1_list = []
                for col in range(n_columns if multi_head else 1):
                    if multi_head:
                        # Get mask for edges belonging to this column
                        col_mask = (valid_edge_col_idx == col)
                        col_indices = torch.where(col_mask)[0]

                        label_valid_col = valid_labels[col_indices]
                        edge_start_nodes = valid_edge_index[0, col_indices]
                        edge_end_nodes = valid_edge_index[1, col_indices]

                        pred_col = impute_models[col]([x_embd[edge_start_nodes], x_embd[edge_end_nodes]])

                        # Check if this is a categorical column
                        is_categorical = col in categorical_cols and col in class_values_per_col

                        if is_categorical:
                            pred_valid_col = pred_col
                        elif pred_col.shape[1] == 1:
                            pred_valid_col = pred_col[:, 0]
                        else:
                            pred_valid_col = pred_col
                    else:
                        label_valid_col = valid_labels
                        pred_col = impute_models[0]([x_embd[valid_edge_index[0], :], x_embd[valid_edge_index[1], :]])
                        is_categorical = False
                        if output_dim == 1:
                            pred_valid_col = pred_col[:int(valid_edge_attr.shape[0] / 2), 0]
                        else:
                            pred_valid_col = pred_col[:int(valid_edge_attr.shape[0] / 2)]

                    # Compute validation loss based on column type and loss_type
                    # Categorical columns ALWAYS use CE loss
                    if is_categorical:
                        valid_loss = F.cross_entropy(pred_valid_col, label_valid_col.long())
                    elif loss_type == 'nll':
                        valid_loss = gaussian_nll_loss(pred_valid_col, label_valid_col)
                    elif loss_type == 'beta_nll':
                        valid_loss = beta_nll_loss(pred_valid_col, label_valid_col)
                    else:
                        valid_loss = F.mse_loss(pred_valid_col, label_valid_col)
                    valid_loss_list.append(valid_loss.item())

                    # For L1 loss / accuracy
                    # Categorical columns ALWAYS use accuracy
                    if is_categorical:
                        # For categorical, compute accuracy instead of L1
                        pred_class = torch.argmax(pred_valid_col, dim=1)
                        accuracy = (pred_class == label_valid_col.long()).float().mean()
                        valid_l1_list.append(accuracy.item())
                    elif pred_valid_col.dim() > 1 and pred_valid_col.shape[1] > 1:
                        l1 = F.l1_loss(pred_valid_col[:, 0], label_valid_col)
                        valid_l1_list.append(l1.item())
                    else:
                        l1 = F.l1_loss(pred_valid_col, label_valid_col)
                        valid_l1_list.append(l1.item())
                valid_loss = np.mean(valid_loss_list)
                valid_l1 = np.mean(valid_l1_list)
                if stopper is not None and stopper.step(valid_loss):
                    logger.info(
                        f"Early stop at epoch {epoch + 1} | "
                        f"valid_loss: {valid_loss:.6f}"
                    )
                    break
                if valid_l1 < best_valid_l1:
                    best_valid_l1 = valid_l1
                    best_valid_l1_epoch = epoch
                    if args.save_model:
                        torch.save(model, log_path + 'model_best_valid_l1.pt')
                        for col in range(n_columns):
                            torch.save(impute_models[col], log_path + f'impute_model_col{col}_best_valid_l1.pt')
                if valid_loss < best_valid_loss:
                    best_valid_nll = valid_loss
                    best_valid_nll_epoch = epoch
                    if args.save_model:
                        torch.save(model, log_path + f'model_best_valid_{args.loss_type}.pt')
                        for col in range(n_columns):
                            torch.save(impute_models[col], log_path + f'impute_model_col{col}_best_valid_{args.loss_typee}.pt')
                Valid_loss.append(valid_loss)
                Valid_l1.append(valid_l1)

            x_embd = model(x, test_input_edge_attr, test_input_edge_index)
            test_loss_list = []
            test_l1_list = []
            for col in range(n_columns if multi_head else 1):
                if multi_head:
                    # Get mask for edges belonging to this column
                    col_mask = (test_edge_col_idx == col)
                    col_indices = torch.where(col_mask)[0]

                    label_test_col = test_labels[col_indices]
                    edge_start_nodes = test_edge_index[0, col_indices]
                    edge_end_nodes = test_edge_index[1, col_indices]

                    pred_col = impute_models[col]([x_embd[edge_start_nodes], x_embd[edge_end_nodes]])

                    # Check if this is a categorical column
                    is_categorical = col in categorical_cols and col in class_values_per_col

                    if is_categorical:
                        # For categorical: compute accuracy
                        pred_class = torch.argmax(pred_col, dim=1)
                        accuracy = (pred_class == label_test_col.long()).float().mean()
                        test_loss_list.append(1.0 - accuracy.item())  # Error rate
                        test_l1_list.append(accuracy.item())  # Accuracy
                    else:
                        pred_test_col = pred_col[:, 0]
                        mse = F.mse_loss(pred_test_col, label_test_col)
                        test_loss_list.append(np.sqrt(mse.item()))
                        l1 = F.l1_loss(pred_test_col, label_test_col)
                        test_l1_list.append(l1.item())
                else:
                    label_test_col = test_labels
                    pred_col = impute_models[0]([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])
                    pred_test_col = pred_col[:int(test_edge_attr.shape[0] / 2), 0]
                    mse = F.mse_loss(pred_test_col, label_test_col)
                    test_loss_list.append(np.sqrt(mse.item()))
                    l1 = F.l1_loss(pred_test_col, label_test_col)
                    test_l1_list.append(l1.item())
            test_loss = np.mean(test_loss_list)
            test_l1 = np.mean(test_l1_list)
            if args.save_prediction:
                if epoch == best_valid_nll_epoch:
                    if multi_head:
                        obj['outputs'][f'best_valid_{args.loss_type}_pred_test'] = []
                        for col in range(n_columns):
                            is_categorical = col in categorical_cols and col in class_values_per_col
                            col_mask = (test_edge_col_idx == col)
                            col_indices = torch.where(col_mask)[0]
                            edge_start_nodes = test_edge_index[0, col_indices]
                            edge_end_nodes = test_edge_index[1, col_indices]
                            pred_col = impute_models[col]([x_embd[edge_start_nodes], x_embd[edge_end_nodes]])
                            if is_categorical:
                                pred = torch.argmax(pred_col, dim=1).detach().cpu().numpy().astype(float)
                            else:
                                pred = pred_col[:, 0].detach().cpu().numpy()
                            obj['outputs'][f'best_valid_{args.loss_type}_pred_test'].append(pred)
                    else:
                        obj['outputs'][f'best_valid_{args.loss_type}_pred_test'] = [
                            impute_models[0]([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])[:int(test_edge_attr.shape[0] / 2), 0].detach().cpu().numpy()
                        ]
                if epoch == best_valid_l1_epoch:
                    if multi_head:
                        obj['outputs']['best_valid_l1_pred_test'] = []
                        for col in range(n_columns):
                            is_categorical = col in categorical_cols and col in class_values_per_col
                            col_mask = (test_edge_col_idx == col)
                            col_indices = torch.where(col_mask)[0]
                            edge_start_nodes = test_edge_index[0, col_indices]
                            edge_end_nodes = test_edge_index[1, col_indices]
                            pred_col = impute_models[col]([x_embd[edge_start_nodes], x_embd[edge_end_nodes]])
                            if is_categorical:
                                pred = torch.argmax(pred_col, dim=1).detach().cpu().numpy().astype(float)
                            else:
                                pred = pred_col[:, 0].detach().cpu().numpy()
                            obj['outputs']['best_valid_l1_pred_test'].append(pred)
                    else:
                        obj['outputs']['best_valid_l1_pred_test'] = [
                            impute_models[0]([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])[:int(test_edge_attr.shape[0] / 2), 0].detach().cpu().numpy()
                        ]

            if args.mode == 'debug':
                torch.save(model, log_path + 'model_{}.pt'.format(epoch))
                for col in range(n_columns):
                    torch.save(impute_models[col], log_path + f'impute_model_col{col}_{epoch}.pt')
            Train_loss.append(train_loss)
            Train_cat_loss.append(train_cat_loss)
            Train_num_loss.append(train_num_loss)
            Test_loss.append(test_loss)
            Test_l1.append(test_l1)
            if epoch == 0 or epoch % 10 == 0:
                log_msg = (
                    f"Epoch [{epoch + 1}/{args.epochs}] | "
                    f"Train loss: {train_loss:.6f} | "
                )
                if cat_losses:
                    log_msg += f"Cat CE: {train_cat_loss:.6f} | "
                if num_losses:
                    log_msg += f"Num {loss_type.upper()}: {train_num_loss:.6f} | "
                if feature_weighter is not None:
                    log_msg += f"Avg grad: {avg_grad:.6f} | "
                log_msg += (
                    f"test loss: {test_loss:.6f} | "
                    f"test l1: {test_l1:.6f}"
                )
                logger.info(log_msg)

                if args.valid > 0.:
                    logger.info(
                        f"Epoch [{epoch + 1}/{args.epochs}] | "
                        f"valid nll: {valid_loss:.6f} | "
                        f"valid l1: {valid_l1:.6f} | "
                    )

    # Aggregate predictions for train/test for output
    if multi_head:
        pred_train = []
        label_train_out = []
        pred_test = []
        label_test_out = []
        train_col_idx_out = []
        test_col_idx_out = []
        for col in range(n_columns):
            is_categorical = col in categorical_cols and col in class_values_per_col

            # Train predictions for this column
            col_mask = (train_edge_col_idx == col)
            col_indices = torch.where(col_mask)[0]
            edge_start_nodes = train_edge_index[0, col_indices]
            edge_end_nodes = train_edge_index[1, col_indices]
            pred_col_train = impute_models[col]([x_embd[edge_start_nodes], x_embd[edge_end_nodes]])

            if is_categorical:
                # For categorical: use argmax to get predicted class
                pred_train.append(torch.argmax(pred_col_train, dim=1).detach().cpu().numpy().astype(float))
            else:
                # For numerical: use first column (mean prediction)
                pred_train.append(pred_col_train[:, 0].detach().cpu().numpy())
            label_train_out.append(train_labels[col_indices].detach().cpu().numpy())
            train_col_idx_out.append(np.full(len(col_indices), col))

            # Test predictions for this column
            col_mask_test = (test_edge_col_idx == col)
            col_indices_test = torch.where(col_mask_test)[0]
            edge_start_nodes_test = test_edge_index[0, col_indices_test]
            edge_end_nodes_test = test_edge_index[1, col_indices_test]
            pred_col_test = impute_models[col]([x_embd[edge_start_nodes_test], x_embd[edge_end_nodes_test]])

            if is_categorical:
                # For categorical: use argmax to get predicted class
                pred_test.append(torch.argmax(pred_col_test, dim=1).detach().cpu().numpy().astype(float))
            else:
                # For numerical: use first column (mean prediction)
                pred_test.append(pred_col_test[:, 0].detach().cpu().numpy())
            label_test_out.append(test_labels[col_indices_test].detach().cpu().numpy())
            test_col_idx_out.append(np.full(len(col_indices_test), col))
        # Concatenate all columns into single arrays for plotting
        pred_train = np.concatenate(pred_train)
        label_train_out = np.concatenate(label_train_out)
        pred_test = np.concatenate(pred_test)
        label_test_out = np.concatenate(label_test_out)
        train_col_idx_out = np.concatenate(train_col_idx_out)
        test_col_idx_out = np.concatenate(test_col_idx_out)
    else:
        # Single-head mode: one model for all columns
        pred_train = impute_models[0]([x_embd[train_edge_index[0]], x_embd[train_edge_index[1]]])[:int(train_edge_attr.shape[0] / 2), 0].detach().cpu().numpy()
        label_train_out = train_labels.detach().cpu().numpy()
        pred_test = impute_models[0]([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])[:int(test_edge_attr.shape[0] / 2), 0].detach().cpu().numpy()
        label_test_out = test_labels.detach().cpu().numpy()
        # Track column indices for per-column plotting in single-head mode
        train_col_idx_out = train_edge_col_idx.detach().cpu().numpy()
        test_col_idx_out = test_edge_col_idx.detach().cpu().numpy()

    obj['curves'] = dict()
    obj['curves']['train_loss'] = Train_loss
    if categorical_cols:
        obj['curves']['train_cat_loss'] = Train_cat_loss
    if len(categorical_cols) < n_columns:
        obj['curves']['train_num_loss'] = Train_num_loss
    if args.valid > 0.:
        obj['curves']['valid_loss'] = Valid_loss
        obj['curves']['valid_l1'] = Valid_l1
    obj['curves']['test_loss'] = Test_loss
    obj['curves']['test_l1'] = Test_l1
    obj['lr'] = Lr

    obj['outputs']['final_pred_train'] = pred_train
    obj['outputs']['label_train'] = label_train_out
    obj['outputs']['final_pred_test'] = pred_test
    obj['outputs']['label_test'] = label_test_out
    # Save results using context manager
    with open(log_path + 'result.pkl', "wb") as f:
        pickle.dump(obj, f)

    # Save final models
    if args.save_model:
        torch.save(model, log_path + 'model.pt')
        if multi_head:
            for col in range(n_columns):
                torch.save(impute_models[col], log_path + f'impute_model_col{col}.pt')
        else:
            torch.save(impute_models[0], log_path + 'impute_model.pt')


    logger.info(f"Saving plots to: {log_path}")
    plot_curve(obj['curves'], log_path+'curves.png',keys=None,
                clip=True, label_min=True, label_end=True)
    plot_curve(obj, log_path+'lr.png',keys=['lr'], 
                clip=False, label_min=False, label_end=False)
    plot_sample(obj['outputs'], log_path+f'{args.epochs}_outputs_{args.output_head}_{args.loss_type}_{args.scaling}.png',
                groups=[['final_pred_train','label_train'],
                        ['final_pred_test','label_test']
                        ], 
                num_points=20)

    # Plotly Express scatter plots
    plot_scatter_px(pred_train, label_train_out, log_path+ f'{args.epochs}_scatter_train_{args.output_head}_{args.loss_type}_{args.scaling}.html',
                    title='Train: Predicted vs True Values',
                    color_by_column=train_col_idx_out)
    plot_scatter_px(pred_test, label_test_out, log_path+ f'{args.epochs}_scatter_test_{args.output_head}_{args.loss_type}_{args.scaling}.html',
                    title='Test: Predicted vs True Values',
                    color_by_column=test_col_idx_out)

    if args.save_prediction and args.valid > 0.:
        plot_sample(obj['outputs'], log_path+'outputs_best_valid.png', 
                    groups=[[f'best_valid_{args.loss_type}_pred_test','label_test'],
                            ['best_valid_l1_pred_test','label_test']
                            ], 
                    num_points=20)
    if args.valid > 0.:
        logger.info("best valid nll is {:.3g} at epoch {}".format(best_valid_nll,best_valid_nll_epoch))
        logger.info("best valid l1 is {:.3g} at epoch {}".format(best_valid_l1,best_valid_l1_epoch))
