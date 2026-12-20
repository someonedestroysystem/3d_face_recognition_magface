from tabulate import tabulate


class ProgressMeter(object):
    def __init__(self, train_metrics, test_metrics, prefix=""):
        self.train_metrics = train_metrics
        self.test_metrics = test_metrics
        self.prefix = prefix

    def display(self):
        print(self.prefix)

        loss_metrics = [
            "loss", "loss_id", "loss_gender", "loss_da_gender",
            "loss_emotion", "loss_da_emotion",
            "loss_pose", "loss_da_pose",
            "loss_facial_hair", "loss_da_facial_hair",
            "loss_spectacles", "loss_da_spectacles",
        ]
        auc_metrics = [
            "auc_gender", "auc_spectacles", "auc_facial_hair", "auc_pose",
            "auc_emotion", "auc_id_cosine", "auc_id_euclidean",
        ]
        centroid_metrics = [
            "centroid_margin", "d_prime", "fisher_ratio",
            "eer", "verification_auc",
            "tar_at_far_1e-2", "tar_at_far_1e-3", "tar_at_far_1e-4",
        ]

        headers = ["Metric", "Train", "Val"]
        rows = []
        for metric in loss_metrics + auc_metrics + centroid_metrics:
            rows.append([
                metric,
                self.train_metrics.get(metric, "-"),
                self.test_metrics.get(metric, "-"),
            ])

        print(tabulate(rows, headers=headers, tablefmt="fancy_grid"))
