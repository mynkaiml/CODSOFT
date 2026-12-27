# CodSoft machine learning projects

Three classification exercises using pandas and scikit-learn. The two text projects use TF-IDF. The fraud example uses transaction features and a class-weighted model.

| Project | Model | Data needed |
| --- | --- | --- |
| [Movie genre prediction](Movie-Genre-Classification.py/Movie_genre.py) | Logistic regression on plot descriptions | `train_data.txt` is included |
| [Credit card fraud detection](Credit-Card-Fraud-Detection/Task-2_credit_card_fraud.py) | Logistic regression with balanced class weights | [Dataset instructions](Credit-Card-Fraud-Detection/README.md) |
| [SMS spam detection](Spam-Detection/Task-4_spam_classifier.py) | Multinomial Naive Bayes | [Dataset instructions](Spam-Detection/README.md) |

## Run the included example

From the repository root in a Python virtual environment, run

```bash
python -m pip install pandas scikit-learn
cd Movie-Genre-Classification.py
python Movie_genre.py
```

The movie script splits the training file into training and validation subsets. It prints accuracy and a classification report. The separate movie test files are available in the folder but this script doesn't use them.

## Run the other tasks

Put the required CSV files next to each script. Run the command for your chosen task from the repository root.

```bash
(cd Spam-Detection && python Task-4_spam_classifier.py)
(cd Credit-Card-Fraud-Detection && python Task-2_credit_card_fraud.py)
```

These commands use a Bash subshell to keep each script in its own data folder. In PowerShell, open a terminal in the corresponding folder and run the Python command.

For the fraud task, compare precision and recall for class `1`. A high accuracy score can hide missed cases when fraudulent transactions are rare.
