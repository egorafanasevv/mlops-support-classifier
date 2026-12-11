ACCURACY_THRESHOLD = 0.8


def passes_gate(accuracy, invalid_rejected, invalid_total):
    return (
        accuracy >= ACCURACY_THRESHOLD
        and invalid_total > 0
        and invalid_rejected == invalid_total
    )