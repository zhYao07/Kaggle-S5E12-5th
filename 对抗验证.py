

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def build_adversarial_dataset(train_df, test_df):
    train = train_df.copy()
    test = test_df.copy()

    train = train.drop(columns=['diagnosed_diabetes'], inplace=False)
    train["is_test"] = 0
    test["is_test"] = 1

    data = pd.concat([train, test], axis=0).reset_index(drop=True)

    X = data.drop(columns=["is_test",'id'])
    y = data["is_test"]

    return X, y


# =========================
# 2. 对抗验证（LightGBM）
# =========================
def adversarial_validation(train_df,test_df,n_splits=5,random_state=42):
    X, y = build_adversarial_dataset(train_df, test_df)

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    aucs = []
    feature_importances = pd.DataFrame()
    feature_importances["feature"] = X.columns

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(
            objective="binary",
            boosting_type="gbdt",
            n_estimators=2000,
            learning_rate=0.02,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )

        val_pred = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_pred)
        aucs.append(auc)

        feature_importances[f"fold_{fold + 1}"] = model.feature_importances_

        print(f"[Fold {fold + 1}] AUC = {auc:.4f}")

    print("=" * 60)
    print(f"Mean AUC: {np.mean(aucs):.4f}")

    feature_importances["importance"] = feature_importances.iloc[:, 1:].mean(axis=1)
    feature_importances = feature_importances.sort_values(
        by="importance", ascending=False
    )

    return model, aucs, feature_importances
if __name__ == "__main__":

    # -------------------------
    # 读取数据
    # -------------------------
    train_df = pd.read_csv(r"C:\Users\86188\Desktop\糖尿病总结\data\train.csv")
    test_df = pd.read_csv(r"C:\Users\86188\Desktop\糖尿病总结\data\test.csv")


    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    # ⚠️ 确保特征一致
  # assert list(train_df.columns) == list(test_df.columns)

    cat_cols = train_df.select_dtypes(include=['object']).columns

    for col in cat_cols:
      train_df[col] = train_df[col].astype('category')
      test_df[col] = test_df[col].astype('category')

    model, aucs, feature_importance = adversarial_validation(train_df=train_df,test_df=test_df,n_splits=5)

    print("\nTop 20 Adversarial Features:")
    print(feature_importance.head(20))
