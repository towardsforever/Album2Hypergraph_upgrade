from collections import defaultdict

class Metrics:
    @staticmethod
    def hit_at_k(predictions, ground_truth, k=1):
        correct = 0
        total = 0
        for pred_list, gt in zip(predictions, ground_truth):
            total += 1
            if gt in pred_list[:k]:
                correct += 1
        return correct / total if total > 0 else 0, correct, total
    
    @staticmethod
    def per_class_accuracy(predictions, ground_truth, class_names):
        correct = defaultdict(int)
        total = defaultdict(int)
        for pred, gt in zip(predictions, ground_truth):
            if gt in class_names:
                total[gt] += 1
                if pred == gt:
                    correct[gt] += 1
        results = {}
        for cls in sorted(total.keys()):
            results[cls] = {
                "accuracy": correct[cls] / total[cls] if total[cls] > 0 else 0,
                "correct": correct[cls],
                "total": total[cls]
            }
        return results
    
    @staticmethod
    def confusion_matrix(predictions, ground_truth, class_list):
        n = len(class_list)
        cm = [[0]*n for _ in range(n)]
        class_to_idx = {c: i for i, c in enumerate(class_list)}
        for pred, gt in zip(predictions, ground_truth):
            if gt in class_to_idx and pred in class_to_idx:
                cm[class_to_idx[gt]][class_to_idx[pred]] += 1
        return cm
    
    @staticmethod
    def inconsistency_rate(pair_predictions):
        total = 0
        inconsistent = 0
        for pair, preds in pair_predictions.items():
            if len(preds) >= 2:
                total += 1
                if len(set(preds)) > 1:
                    inconsistent += 1
        return inconsistent / total if total > 0 else 0, inconsistent, total
