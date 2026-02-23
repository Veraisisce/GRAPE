import numpy as np
import torch
import torch.nn.functional as F
import pickle

from loguru import logger

from models.gnn_model import get_gnn
from models.prediction_model import MLPNet
from utils.plot_utils import plot_curve, plot_sample, plot_scatter_px
from utils.utils import build_optimizer, objectview, get_known_mask, mask_edge

def train_gnn_y(data, args, log_path, device=torch.device('cpu')):
    model = get_gnn(data, args).to(device)

    if args.impute_hiddens == '':
        impute_hiddens = []
    else:
        impute_hiddens = list(map(int, args.impute_hiddens.split('_')))
    if args.concat_states:
        input_dim = args.node_dim * len(model.convs) * 2
    else:
        input_dim = args.node_dim * 2

    # Determine output dimension based on loss type
    loss_type = getattr(args, 'loss_type', 'mse')
    if hasattr(args, 'ce_loss') and args.ce_loss:
        output_dim = len(data.class_values)
    elif loss_type == 'nll':
        output_dim = 2
    else:
        output_dim = 1
    impute_model = MLPNet(input_dim, output_dim,
                            hidden_layer_sizes=impute_hiddens,
                            hidden_activation=args.impute_activation,
                            dropout=args.dropout).to(device)

    if args.predict_hiddens == '':
        predict_hiddens = []
    else:
        predict_hiddens = list(map(int, args.predict_hiddens.split('_')))
    n_row, n_col = data.df_X.shape

    multi_head = (args.output_head == 'multi') and n_col > 1
    if multi_head:
        impute_models = [
            MLPNet(input_dim, output_dim,
                   hidden_layer_sizes=impute_hiddens,
                   hidden_activation=args.impute_activation,
                   dropout=args.dropout).to(device)
            for _ in range(n_col)
        ]
    else:
        impute_models = [
            MLPNet(input_dim, output_dim,
                   hidden_layer_sizes=impute_hiddens,
                   hidden_activation=args.impute_activation,
                   dropout=args.dropout).to(device)
        ]
    predict_model = MLPNet(n_col, 1,
                           hidden_layer_sizes=predict_hiddens,
                           dropout=args.dropout).to(device)

    trainable_parameters = list(model.parameters())
    for impute_model in impute_models:
        trainable_parameters += list(impute_model.parameters())
    logger.info("total trainable_parameters: ", len(trainable_parameters))

    # build optimizer
    scheduler, opt = build_optimizer(args, trainable_parameters)

    # train
    Train_loss = []
    Test_rmse = []
    Test_l1 = []
    Lr = []

    x = data.x.clone().detach().to(device)
    y = data.y.clone().detach().to(device)
    edge_index = data.edge_index.clone().detach().to(device)
    train_edge_index = data.train_edge_index.clone().detach().to(device)
    train_edge_attr = data.train_edge_attr.clone().detach().to(device)
    all_train_y_mask = data.train_y_mask.clone().detach().to(device)
    test_y_mask = data.test_y_mask.clone().detach().to(device)
    train_y_mask = all_train_y_mask.clone().detach().to(device)

    if multi_head:
        all_train_edge_col_idx = data.train_edge_col_idx.clone().detach().to(device)

    logger.info("all y num is {}, train num is {}, test num is {}".format(
        all_train_y_mask.shape[0], torch.sum(train_y_mask), torch.sum(test_y_mask)))

    for epoch in range(args.epochs):
        model.train()
        for impute_model in impute_models:
            impute_model.train()
        predict_model.train()

        known_mask = get_known_mask(args.known, int(train_edge_attr.shape[0] / 2)).to(device)
        double_known_mask = torch.cat((known_mask, known_mask), dim=0)
        known_edge_index, known_edge_attr = mask_edge(train_edge_index, train_edge_attr, double_known_mask, True)

        opt.zero_grad()
        x_embd = model(x, known_edge_attr, known_edge_index)

        # Initialize X tensor to store imputed values
        X = torch.zeros(n_row, n_col, device=device)

        for col in range(n_col if multi_head else 1):
            if multi_head:
                # Get mask for edges belonging to this column
                col_mask = (all_train_edge_col_idx == col)
                # Get indices for this column's edges in the first half (forward edges)
                col_indices = torch.where(col_mask)[0]

                # Get the row indices for these edges (which samples they belong to)
                # Edge i corresponds to sample (i // n_col) and column (i % n_col)
                # But we're working with train edges, so we need to map back
                edge_start_nodes = train_edge_index[0, col_indices]  # sample node indices

                pred_col = impute_models[col]([x_embd[train_edge_index[0, col_indices]],
                                                x_embd[train_edge_index[1, col_indices]]])
                # Assign predictions to the correct rows in X
                X[edge_start_nodes, col] = pred_col[:, 0]
            else:
                # For non-multihead, predict all edges and reshape
                pred_all = impute_models[0]([x_embd[edge_index[0, :int(n_row * n_col)]],
                                             x_embd[edge_index[1, :int(n_row * n_col)]]])
                X = pred_all[:, 0].reshape(n_row, n_col)
                break  # Only one iteration needed

        pred = predict_model(X)[:, 0]
        pred_train = pred[train_y_mask]
        label_train = y[train_y_mask]

        loss = F.mse_loss(pred_train, label_train)
        loss.backward()
        opt.step()
        train_loss = loss.item()
        if scheduler is not None:
            scheduler.step(epoch)
        for param_group in opt.param_groups:
            Lr.append(param_group['lr'])

        model.eval()
        for impute_model in impute_models:
            impute_model.eval()
        predict_model.eval()
        with torch.no_grad():
            x_embd = model(x, train_edge_attr, train_edge_index)

            # Initialize X tensor for evaluation
            X_eval = torch.zeros(n_row, n_col, device=device)

            for col in range(n_col if multi_head else 1):
                if multi_head:
                    # Get mask for edges belonging to this column
                    col_mask = (all_train_edge_col_idx == col)
                    col_indices = torch.where(col_mask)[0]
                    edge_start_nodes = train_edge_index[0, col_indices]

                    pred_col = impute_models[col]([x_embd[train_edge_index[0, col_indices]],
                                                    x_embd[train_edge_index[1, col_indices]]])
                    X_eval[edge_start_nodes, col] = pred_col[:, 0]
                else:
                    pred_all = impute_models[0]([x_embd[edge_index[0, :int(n_row * n_col)]],
                                                 x_embd[edge_index[1, :int(n_row * n_col)]]])
                    X_eval = pred_all[:, 0].reshape(n_row, n_col)
                    break

            pred = predict_model(X_eval)[:, 0]
            pred_test = pred[test_y_mask]
            label_test = y[test_y_mask]
            mse = F.mse_loss(pred_test, label_test)
            test_rmse = np.sqrt(mse.item())
            l1 = F.l1_loss(pred_test, label_test)
            test_l1 = l1.item()

            Train_loss.append(train_loss)
            Test_rmse.append(test_rmse)
            Test_l1.append(test_l1)
            if epoch == 0 or epoch % 10 == 0:
                logger.info(
                    f"Epoch [{epoch + 1}/{args.epochs}] | "
                    f"Train loss: {train_loss:.6f} | "
                    f"test rmse: {test_rmse:.6f} | "
                    f"test l1: {test_l1:.6f} | "

                )

    pred_train = pred_train.detach().cpu().numpy()
    label_train = label_train.detach().cpu().numpy()
    pred_test = pred_test.detach().cpu().numpy()
    label_test = label_test.detach().cpu().numpy()

    obj = dict()
    obj['args'] = args
    obj['curves'] = dict()
    obj['curves']['train_loss'] = Train_loss

    obj['curves']['test_rmse'] = Test_rmse
    obj['curves']['test_l1'] = Test_l1
    obj['lr'] = Lr
    obj['outputs'] = dict()
    obj['outputs']['pred_train'] = pred_train
    obj['outputs']['label_train'] = label_train
    obj['outputs']['pred_test'] = pred_test
    obj['outputs']['label_test'] = label_test
    pickle.dump(obj, open(log_path + 'result.pkl', "wb"))

    torch.save(model, log_path + 'model.pt')
    torch.save(impute_model, log_path + 'impute_model.pt')
    torch.save(predict_model, log_path + 'predict_model.pt')

    # obj = objectview(obj)
    plot_curve(obj['curves'], log_path+'curves.png',keys=None, 
                clip=True, label_min=True, label_end=True)
    plot_curve(obj, log_path+'lr.png',keys=['lr'], 
                clip=False, label_min=False, label_end=False)
    plot_sample(obj['outputs'], log_path+'outputs.png', 
                groups=[['pred_train','label_train'],
                        ['pred_test','label_test']
                        ], 
                num_points=20)
    # Plotly Express scatter plots
    plot_scatter_px(pred_train, label_train, log_path+ f'{args.epochs}_scatter_train_{args.output_head}_{args.loss_mode}.html',
                    title='Train: Predicted vs True Values',
                    )
    plot_scatter_px(pred_test, label_test, log_path+f'{args.epochs}_scatter_test_{args.output_head}_{args.scaling}.html',
                    title='Test: Predicted vs True Values',
                    )

