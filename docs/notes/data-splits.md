# How matches are split and why
Matches are split by date, never at random. Train is everything before July 2024. Validation is July 2024 to June 2025 and is the only data used to compare experiments. Test is July 2025 on and is only for reporting the final score. Choosing models on the test set would make its score meaningless.
