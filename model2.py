from sklearn.tree import DecisionTreeClassifier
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
        "decision_tree",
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
        task_name="decision_tree",
    )

    dt_config = config["decision_tree"]
    decision_tree_model = DecisionTreeClassifier(
        random_state=config["random_state"],
        max_depth=dt_config["max_depth"],
    )

    task.connect({
        "max_depth": dt_config["max_depth"],
        "criterion": decision_tree_model.criterion,
        "min_samples_leaf": decision_tree_model.min_samples_leaf,
        "random_state": config["random_state"],
    })

    data = get_data()
    train(decision_tree_model, data["x_train"], data["y_train"])
    test(decision_tree_model, data["x_test"], data["y_test"], task)

    task.get_logger().report_scalar(
        "tree_structure", "n_leaves", value=decision_tree_model.get_n_leaves(), iteration=0
    )
    task.get_logger().report_scalar(
        "tree_structure", "max_depth_actual", value=decision_tree_model.get_depth(), iteration=0
    )

    task.close()
