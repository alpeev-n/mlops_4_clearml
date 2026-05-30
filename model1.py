from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
import numpy as np
from clearml import Task

from config import config
from data import get_data


def train(model, x_train, y_train) -> None:
    model.fit(x_train, y_train)


def test(model, x_test, y_test, task: Task) -> None:
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)

    classes = np.unique(y_test)
    y_test_bin = label_binarize(y_test, classes=classes)

    accuracy = accuracy_score(y_true=y_test, y_pred=y_pred)
    f1 = f1_score(y_true=y_test, y_pred=y_pred, average="weighted")
    auc_roc = roc_auc_score(y_test_bin, y_prob, multi_class="ovr", average="weighted")
    cm = confusion_matrix(y_true=y_test, y_pred=y_pred)

    logger = task.get_logger()
    logger.report_scalar("metrics", "accuracy", value=accuracy, iteration=0)
    logger.report_scalar("metrics", "f1_score", value=f1, iteration=0)
    logger.report_scalar("metrics", "auc_roc", value=auc_roc, iteration=0)
    logger.report_confusion_matrix(
        "confusion_matrix",
        "logistic_regression",
        matrix=cm,
        xaxis="Predicted",
        yaxis="Actual",
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC-ROC:  {auc_roc:.4f}")


if __name__ == "__main__":
    task = Task.init(
        project_name="mlops_4_clearml",
        task_name="logistic_regression",
    )

    lr_config = config["logistic_regression"]
    logistic_regression_model = LogisticRegression(
        max_iter=lr_config["max_iter"],
    )

    task.connect({
        "max_iter": lr_config["max_iter"],
        "C": logistic_regression_model.C,
        "regularization": logistic_regression_model.penalty,
        "solver": logistic_regression_model.solver,
    })

    data = get_data()
    train(logistic_regression_model, data["x_train"], data["y_train"])
    test(logistic_regression_model, data["x_test"], data["y_test"], task)

    task.close()
