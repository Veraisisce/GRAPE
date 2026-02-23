import pandas as pd
import os.path as osp
import inspect
from torch_geometric.data import Data
from sklearn import preprocessing
from loguru import logger
import torch
import numpy as np


from utils.utils import get_known_mask, mask_edge, one_hot


def detect_categorical_columns(df, max_unique_ratio=0.05, max_unique_count=10):
    """
    Automatically detect categorical columns in a dataframe.

    A column is considered categorical if:
    - It has dtype 'object' or 'category', OR
    - It has a small number of unique values (< max_unique_count), OR
    - The ratio of unique values to total rows is small (< max_unique_ratio), AND
    - All values are integers (or close to integers)

    Args:
        df: DataFrame to analyze
        max_unique_ratio: Maximum ratio of unique values to total rows to be considered categorical
        max_unique_count: Maximum number of unique values to be considered categorical

    Returns:
        list of column indices that are categorical
    """
    # First, detect columns with object or category dtype
    categorical_by_dtype = df.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_cols = [df.columns.get_loc(col) for col in categorical_by_dtype]

    # Then, detect numerical columns that behave like categorical
    nrow, ncol = df.shape

    for col in range(ncol):
        if col in categorical_cols:
            continue  # Already detected as categorical

        col_data = df.iloc[:, col]
        n_unique = col_data.nunique()
        unique_ratio = n_unique / nrow

        # Check if values are integers (or very close to integers)
        try:
            is_integer_like = np.allclose(col_data.values, np.round(col_data.values), rtol=1e-5, atol=1e-5)
        except (TypeError, ValueError):
            # If comparison fails (e.g., for string columns), skip
            continue

        # A column is categorical if it has few unique values and is integer-like
        if is_integer_like and (n_unique <= max_unique_count or unique_ratio <= max_unique_ratio):
            categorical_cols.append(col)

    return sorted(categorical_cols)


def create_node(df, mode):
    if mode == 0:  # onehot feature node, all 1 sample node
        nrow, ncol = df.shape
        feature_ind = np.array(range(ncol))
        feature_node = np.zeros((ncol, ncol))
        feature_node[np.arange(ncol), feature_ind] = 1
        sample_node = [[1] * ncol for i in range(nrow)]
        node = sample_node + feature_node.tolist()
    elif mode == 1:  # onehot sample and feature node
        nrow, ncol = df.shape
        feature_ind = np.array(range(ncol))
        feature_node = np.zeros((ncol, ncol + 1))
        feature_node[np.arange(ncol), feature_ind + 1] = 1
        sample_node = np.zeros((nrow, ncol + 1))
        sample_node[:, 0] = 1
        node = sample_node.tolist() + feature_node.tolist()
    return node


def create_edge(df):
    n_row, n_col = df.shape
    edge_start = []
    edge_end = []
    for x in range(n_row):
        edge_start = edge_start + [x] * n_col  # obj
        edge_end = edge_end + list(n_row + np.arange(n_col))  # att
    edge_start_new = edge_start + edge_end
    edge_end_new = edge_end + edge_start
    return (edge_start_new, edge_end_new)


def create_edge_attr(df, categorical_cols=None):
    """
    Create edge attributes from dataframe.

    Args:
        df: DataFrame with features
        categorical_cols: list of column indices that are categorical

    Returns:
        edge_attr: list of edge attributes (uniform dimension)
        class_values_per_col: dict mapping col_idx -> unique class values (for categorical cols)
    """
    nrow, ncol = df.shape
    edge_attr = []
    class_values_per_col = {}

    # Detect categorical columns if not specified
    if categorical_cols is None:
        categorical_cols = []

    # Get unique values for categorical columns
    for col in categorical_cols:
        unique_vals = np.sort(df.iloc[:, col].unique())
        class_values_per_col[col] = unique_vals

    # For categorical columns, we store the class index (not one-hot)
    # This keeps edge_attr dimension uniform at 1
    for i in range(nrow):
        for j in range(ncol):
            val = df.iloc[i, j]
            if j in categorical_cols:
                # Store class index instead of one-hot
                class_vals = class_values_per_col[j]
                class_idx = np.where(class_vals == val)[0][0]
                edge_attr.append([float(class_idx)])
            else:
                edge_attr.append([float(val)])

    # Duplicate for bidirectional edges
    edge_attr = edge_attr + edge_attr
    return edge_attr, class_values_per_col


def get_data(df_X, df_y, node_mode, train_edge_ratio, train_y_prob, seed=0,
             scaling='minmax', output_head='multi', log_transform=False,
             categorical_cols=None, ):
    """
    Create graph data from dataframe.

    Args:
        df_X: DataFrame with features
        df_y: DataFrame with target
        node_mode: node feature mode (0 or 1)
        train_edge_ratio: ratio of edges to use for training
        train_y_prob: probability of y being in training set
        seed: random seed
        scaling: 'minmax', 'zscore', or 'none'
        output_head: 'single' or 'multi'
        log_transform: if True, apply log transform before scaling
        categorical_cols: list of column indices that are categorical
        one_hot_edge: if True, use one-hot encoding for categorical edge attributes

    """
    if len(df_y.shape) == 1:
        df_y = df_y.to_numpy()
    elif len(df_y.shape) == 2:
        df_y = df_y[0].to_numpy()

    # Determine which columns are numerical (for scaling)
    if categorical_cols is None:
        categorical_cols = []
    numerical_cols = [i for i in range(df_X.shape[1]) if i not in categorical_cols]

    # Apply log transform to numerical columns only
    if log_transform and len(numerical_cols) > 0:
        x = df_X.values.copy()
        for col in numerical_cols:
            col_data = x[:, col]
            min_val = col_data.min()
            if min_val <= 0:
                col_data = col_data + np.abs(min_val) + 1
            x[:, col] = np.log1p(col_data)
        df_X = pd.DataFrame(x)

    # Apply scaling to numerical columns only
    if scaling == 'minmax' and len(numerical_cols) > 0:
        x = df_X.values.copy()
        scaler = preprocessing.MinMaxScaler()
        x[:, numerical_cols] = scaler.fit_transform(x[:, numerical_cols])
        df_X = pd.DataFrame(x)
    elif scaling == 'zscore' and len(numerical_cols) > 0:
        x = df_X.values.copy()
        scaler = preprocessing.StandardScaler()
        x[:, numerical_cols] = scaler.fit_transform(x[:, numerical_cols])
        df_X = pd.DataFrame(x)

    edge_start, edge_end = create_edge(df_X)
    edge_index = torch.tensor([edge_start, edge_end], dtype=int)

    # Create edge attributes with optional one-hot encoding for categorical
    edge_attr_list, class_values_per_col = create_edge_attr(df_X, categorical_cols)
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

    node_init = create_node(df_X, node_mode)
    x = torch.tensor(node_init, dtype=torch.float)
    y = torch.tensor(df_y, dtype=torch.float)

    torch.manual_seed(seed)

    if  output_head =='multi'and df_X.shape[1] > 1:
        ncol = df_X.shape[1]
        nrow = df_X.shape[0]

        # Create edge mask for train/test split
        # edge_attr has shape [n_edges, 1] where n_edges = 2 * nrow * ncol (bidirectional)
        # First half is forward edges, second half is backward edges
        half_edges = edge_attr.shape[0] // 2  # nrow * ncol

        train_edge_mask = get_known_mask(train_edge_ratio, half_edges)
        double_train_edge_mask = torch.cat((train_edge_mask, train_edge_mask), dim=0)

        train_edge_index, train_edge_attr = mask_edge(edge_index, edge_attr, double_train_edge_mask, True)
        test_edge_index, test_edge_attr = mask_edge(edge_index, edge_attr, ~double_train_edge_mask, True)

        # For multihead: we need to know which column each edge belongs to
        # Edge order in create_edge: for each row, iterate through all columns
        # So edge i belongs to column (i % ncol)
        all_edge_col_idx = torch.tensor([i % ncol for i in range(half_edges)], dtype=torch.long)

        # Get column indices for train and test edges
        train_indices = torch.where(train_edge_mask)[0]
        test_indices = torch.where(~train_edge_mask)[0]

        train_edge_col_idx = all_edge_col_idx[train_indices]
        test_edge_col_idx = all_edge_col_idx[test_indices]

        # Create labels per column: shape [n_train_edges, ncol] and [n_test_edges, ncol]
        # Each edge has a label for its corresponding column
        train_labels = train_edge_attr[:train_edge_attr.shape[0] // 2, 0]
        test_labels = test_edge_attr[:test_edge_attr.shape[0] // 2, 0]

        # mask the y-values during training
        train_y_mask = get_known_mask(train_y_prob, y.shape[0])
        test_y_mask = ~train_y_mask

        data = Data(
            x=x, y=y,
            edge_index=edge_index,
            edge_attr=edge_attr,
            train_y_mask=train_y_mask,
            test_y_mask=test_y_mask,

            train_labels=train_labels,
            test_labels=test_labels,

            train_edge_attr=train_edge_attr,
            test_edge_attr=test_edge_attr,

            train_edge_index=train_edge_index,
            test_edge_index=test_edge_index,

            # Store column indices for each edge (for multihead)
            train_edge_col_idx=train_edge_col_idx,
            test_edge_col_idx=test_edge_col_idx,

            # Store number of columns for multihead
            n_columns=ncol,

            # Store class values per categorical column
            class_values_per_col=class_values_per_col,

            df_X=df_X,
            df_y=df_y,
            edge_attr_dim=edge_attr.shape[-1],
            user_num=df_X.shape[0]
        )

        return data
    else:
        #set seed to fix known/unknwon edges
        torch.manual_seed(seed)
        #keep train_edge_ratio of all edges
        train_edge_mask = get_known_mask(train_edge_ratio, int(edge_attr.shape[0] / 2))
        double_train_edge_mask = torch.cat((train_edge_mask, train_edge_mask), dim=0)

        #mask edges based on the generated train_edge_mask
        #train_edge_index is known, test_edge_index in unknwon, i.e. missing
        train_edge_index, train_edge_attr = mask_edge(edge_index, edge_attr,
                                                      double_train_edge_mask, True)
        train_labels = train_edge_attr[:int(train_edge_attr.shape[0] / 2), 0]
        test_edge_index, test_edge_attr = mask_edge(edge_index, edge_attr,
                                                    ~double_train_edge_mask, True)
        test_labels = test_edge_attr[:int(test_edge_attr.shape[0] / 2), 0]
        #mask the y-values during training, i.e. how we split the training and test sets
        train_y_mask = get_known_mask(train_y_prob, y.shape[0])
        test_y_mask = ~train_y_mask

        # Also track column indices in single-head mode for per-column plotting
        ncol = df_X.shape[1]
        half_edges = int(edge_attr.shape[0] / 2)
        all_edge_col_idx = torch.tensor([i % ncol for i in range(half_edges)], dtype=torch.long)
        train_indices = torch.where(train_edge_mask)[0]
        test_indices = torch.where(~train_edge_mask)[0]
        train_edge_col_idx = all_edge_col_idx[train_indices]
        test_edge_col_idx = all_edge_col_idx[test_indices]

        data = Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr,
                    train_y_mask=train_y_mask, test_y_mask=test_y_mask,
                    train_edge_index=train_edge_index, train_edge_attr=train_edge_attr,
                    train_edge_mask=train_edge_mask, train_labels=train_labels,
                    test_edge_index=test_edge_index, test_edge_attr=test_edge_attr,
                    test_edge_mask=~train_edge_mask, test_labels=test_labels,
                    train_edge_col_idx=train_edge_col_idx,
                    test_edge_col_idx=test_edge_col_idx,
                    class_values_per_col=class_values_per_col,
                    df_X=df_X, df_y=df_y,
                    edge_attr_dim=train_edge_attr.shape[-1],
                    user_num=df_X.shape[0],
                    n_columns=df_X.shape[1]
                    )

        return data


def load_data(args):
    uci_path = osp.dirname(osp.abspath(inspect.getfile(inspect.currentframe())))
    df_np = np.loadtxt(uci_path + '/raw_data/{}/data/data.txt'.format(args.data))
    df_y = pd.DataFrame(df_np[:, -1:])
    df_X = pd.DataFrame(df_np[:, :])
    if not hasattr(args, 'split_sample'):
        args.split_sample = 0

    # Get optional arguments with defaults
    log_transform = getattr(args, 'log_transform', False)



    # Parse categorical columns if specified
    categorical_cols_str = getattr(args, 'categorical_cols', None)
    if categorical_cols_str == 'auto':
        # Automatically detect categorical columns
        categorical_cols = detect_categorical_columns(df_X)
        if categorical_cols:
            logger.info(f"Auto-detected categorical columns: {categorical_cols}")
    elif categorical_cols_str and categorical_cols_str != '':
        categorical_cols = list(map(int, categorical_cols_str.split('_')))
    else:
        categorical_cols = None
        logger.info("No categorical column Auto-detected ")

    data = get_data(df_X, df_y, args.node_mode, args.train_edge, args.train_y,
                    args.seed, args.scaling, args.output_head, log_transform,
                    categorical_cols, )
    return data
