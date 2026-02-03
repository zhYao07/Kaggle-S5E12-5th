'''
    加入外部数据集训练，只做TE 不给外部数据集加权重
'''
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

target = 'diagnosed_diabetes'
train = pd.read_csv(r'C:\Users\86188\Desktop\Diabetes_Challenge_Predictions\data\train.csv', index_col='id') # 训练集
test = pd.read_csv(r'C:\Users\86188\Desktop\Diabetes_Challenge_Predictions\data\test.csv', index_col='id') # 测试集
orig = pd.read_csv(r'C:\Users\86188\Desktop\Diabetes_Challenge_Predictions\data\diabetes_dataset.csv') # 外部数据集

# 拼接,将外部数据集挑选出对应的列拼到训练集中,
train = pd.concat([train, orig[train.columns]], axis=0, ignore_index=True)

state = 42 # 随机种子
n_splits = 10 # 10 折交叉验证
early_stop = 200 # 早停
metric = 'roc_auc' # 指标

# 在已有的数据中,有两种类型的数据,类别型和数值型,为了后续的模型训练等,要进行区分
y = train[target]
X = train.drop(columns=[target])

num_features = X.select_dtypes(exclude=['object', 'bool']).columns.tolist()
cat_features = X.select_dtypes(include=['object', 'bool']).columns.tolist()
# 这三个特征虽然是数值类型,但是实际上需要当作类别型进行处理
to_cat = ['family_history_diabetes', 'hypertension_history', 'cardiovascular_history']
cat_features = list(set(cat_features + to_cat))
num_features = [c for c in num_features if c not in to_cat]

combine = pd.concat([X, test], axis=0, ignore_index=True)


# 特征提取,对每一类都算一个概率,频次以及对类别频次特征
def feature_engineering(data, orig, target, num_features, cat_features):
    df = data.copy()

    global_mean = orig[target].mean()
    global_count = 0

    for c in num_features + cat_features:
        for agg in ['mean', 'count']:
            col = f'{c}_org_{agg}'
            tmp = orig.groupby(c)[target].agg(agg).rename(col).reset_index()
            df = df.merge(tmp, on=c, how='left')
            df[col] = df[col].fillna(global_mean if agg == 'mean' else global_count)
    
    for c in cat_features:
        freqs = df[c].value_counts(normalize=True)
        df[f'{c}_fe'] = df[c].map(freqs)
    
    df[cat_features] = df[cat_features].astype('category')
    return df


combine = feature_engineering(combine, orig, target, num_features, cat_features)

# 把提取特征后的数据再分出来
X = combine.iloc[:len(X)].copy()
test = combine.iloc[len(X):].copy()
# 添加连续的ID特征
X['id_feature'] = range(len(X))  # 0, 1, 2, ..., len(X) - 1
test['id_feature'] = range(len(X), len(X) + len(test))  # len(X), len(X) + 1, ..., len(X) + len(test) - 1

# 更新一下特征列表
num_features = test.select_dtypes(exclude=['object', 'bool', 'category']).columns.tolist()
cat_features = test.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()

# ===== 模型参数配置 =====
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'random_state': state,
    'verbosity': -1,
    'n_jobs': -1,
    'learning_rate': 0.01,
    'lambda_l1': 6.780537184218281,
    'lambda_l2': 1.134330929497114,
    'feature_fraction': 0.1007615968427798,
    'bagging_fraction': 0.7215917619002097,
    'bagging_freq': 1,
    'max_depth': 4,
    'min_child_weight': 5,
    'device': 'cpu'  # 如果有GPU可以改为'gpu'
}

# ===== 初始化 =====
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=state)
oof_pred = np.zeros(len(X), dtype=float)
test_pred = np.zeros(len(test), dtype=float)
scores = []

# ===== 样本权重设置 =====
# 原始训练集长度 + 外部数据集长度
original_train_len = len(train) - len(orig)
# 权重: 原始数据×1, 第一部分外部数据×16, 第二部分外部数据×8
w_full = np.array([1] * 678260 + [16] * 21740 + [8] * 100000)

print("=" * 50)
print("开始 10 折交叉验证训练 (LightGBM)")
print("=" * 50)

# ===== K折交叉验证 =====
for n_fold, (train_idx, valid_idx) in enumerate(folds.split(X, y)):
    print(f"\n{'=' * 20} Fold {n_fold + 1}/{n_splits} {'=' * 20}")

    # 划分数据
    X_train = X.iloc[train_idx].copy()
    y_train = y.iloc[train_idx].copy()
    X_val = X.iloc[valid_idx].copy()
    y_val = y.iloc[valid_idx].copy()
    X_test = test.copy()

    # 获取对应的权重
    w_train = w_full[train_idx]
    w_val = w_full[valid_idx]

    # ===== 目标编码 (Target Encoding) =====
    # 对类别特征进行目标编码
    
    te = TargetEncoder(random_state=42, shuffle=True, cv=5, smooth=15)
    X_train[cat_features] = te.fit_transform(X_train[cat_features], y_train).astype('float32')
    X_val[cat_features] = te.transform(X_val[cat_features]).astype('float32')
    X_test[cat_features] = te.transform(X_test[cat_features]).astype('float32')
    
    # ===== 创建LightGBM数据集 =====
    train_data = lgb.Dataset(X_train, label=y_train, weight=w_train)
    valid_data = lgb.Dataset(X_val, label=y_val, weight=w_val, reference=train_data)

    # ===== 训练模型 =====
    model = lgb.train(
        params=lgb_params,
        train_set=train_data,
        valid_sets=[valid_data],
        valid_names=['valid'],
        num_boost_round=10000,
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stop),
            lgb.log_evaluation(period=1000)  # 每100轮打印一次
        ]
    )

    # ===== 预测 =====
    y_pred_val = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred_test = model.predict(X_test, num_iteration=model.best_iteration)

    # 保存OOF预测
    oof_pred[valid_idx] = y_pred_val
    test_pred += y_pred_test / n_splits

    # ===== 计算并打印分数 =====
    fold_score = roc_auc_score(y_val, y_pred_val)
    scores.append(fold_score)
    print(f"Fold {n_fold + 1} ROC AUC: {fold_score:.6f}")
    print(f"Best iteration: {model.best_iteration}")

# ===== 总体评分 =====
print("\n" + "=" * 50)
print("训练完成！")
print("=" * 50)
overall_score = roc_auc_score(y, oof_pred)
print(f"OOF ROC AUC Score: {overall_score:.6f}")
print(f"CV Mean Score: {np.mean(scores):.6f} (+/- {np.std(scores):.6f})")
print(f"各折分数: {[f'{s:.6f}' for s in scores]}")


# ===== 保存OOF结果 =====
oof_df = pd.DataFrame({
    'id': range(len(oof_pred)),
    'diagnosed_diabetes': oof_pred
})
oof_df.to_csv('oof_predictions_lgb.csv', index=False)
print(f"\nOOF预测结果已保存: oof_predictions_lgb.csv")
print(f"OOF样本数: {len(oof_df)}")
print(f"\n前5行OOF预测结果:")
print(oof_df.head())


# ===== 生成提交文件 =====
submission = pd.DataFrame({
    'id':range(700000,700000+len(test)),
    'diagnosed_diabetes':test_pred
})
submission.to_csv('submission_lgb.csv', index=False)
print(f"\n提交文件已保存: submission_lgb.csv")
print(f"预测样本数: {len(submission)}")
print(f"\n前5行预测结果:")
print(submission.head())

oof = pd.DataFrame({
    'id': range(len(oof_pred)),
    'diagnosed_diabetes': oof_pred
})
print("Submission file saved as oof_lgb.csv")
train = pd.read_csv(r"C:\Users\86188\Desktop\Diabetes_Challenge_Predictions\data\train.csv")
oof = oof[(oof['id'] >= 678261) & (oof['id'] <= 699999)]
labels_filtered = train[(train['id'] >= 678261) & (train['id'] <= 699999)]['diagnosed_diabetes']
auc = roc_auc_score(labels_filtered, oof['diagnosed_diabetes'])
print("True auc:",auc)