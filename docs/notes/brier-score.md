# Reading the Brier score
Brier score is the average squared gap between the predicted chance and what happened (1 or 0). Lower is better. Always saying 50% scores 0.25. A slice of close matches has a high Brier score even for a perfect model, so compare a slice with the error its own percentages imply before calling it a weak spot.
