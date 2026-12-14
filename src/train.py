import keras

from data import load_data, read_labels
from model import build_model

EPOCHS = 20

def get_class_weights():
    """Make cliffs count more, since there are fewer of them."""
    _, labels = read_labels("train")
    total = len(labels)
    cliffs = sum(label[0] for label in labels)
    no_cliffs = total - cliffs
    weights = {0: total / (2 * no_cliffs), 1: total / (2 * cliffs)}
    print(f"Class weights: no cliff = {weights[0]:.2f}, cliff = {weights[1]:.2f}")
    return weights

def main():
    train_data = load_data("train", shuffle=True)
    val_data = load_data("val")
    model = build_model()

    # Set up how the model learns and what we want to measure
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.Recall(name="recall")],
    )

       # Save the round with the lowest val loss, not just the last round
    best = keras.callbacks.ModelCheckpoint(
        "models/practice_classifier.keras",
        monitor="val_loss",
        save_best_only=True,
    )
    model.fit(train_data, validation_data=val_data, epochs=EPOCHS,
              class_weight=get_class_weights(), callbacks=[best])

if __name__ == "__main__":
    main()