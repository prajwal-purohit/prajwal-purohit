<p align="center">
  <img src="assets/portrait.svg" width="100%" alt="Animated portrait in white dots on a black background" />
</p>

## Machine learning and data science

I use **Python, SQL and statistics** to explore datasets, build predictive models and understand where their predictions go wrong. My work spans regression, classification and clustering. When I evaluate a model, I pay particular attention to the cases it misses and whether a simpler approach would perform just as well.

### Exploring and preparing data

I start by checking what each row represents, how the target is defined and which features would be available at prediction time. In **MySQL**, I group records and calculate counts, averages and totals to compare segments. In **pandas and NumPy**, I inspect data types, missing values and category frequencies. I look for identifiers and constant columns that add little information to a model.

I use **Seaborn and Matplotlib** to examine distributions and relationships between variables. In my [sales regression analysis](https://github.com/prajwal-purohit/Data-Science-DataMites/blob/main/Projects/Linear-Regression.ipynb), I used box plots and the interquartile range to flag unusual advertising budgets. I then fitted a multiple linear regression model to estimate sales from spending on television, radio and newspapers. I used mean absolute error to describe the average size of a prediction error in sales units and root mean squared error to see how strongly large misses affected the result.

### Training and comparing models

In [LoanLens](https://github.com/prajwal-purohit/Loan-Lens), I built a **scikit-learn pipeline** that handles numerical and categorical features separately. I filled missing numerical values with medians and standardized the features. For categorical variables, I filled gaps with the most frequent value and applied one-hot encoding. I fitted these steps within each training fold so that validation records could not influence the preprocessing.

I used stratified five-fold cross-validation to compare logistic regression, support vector machines, decision trees, random forests and gradient boosting. I tuned each model with grid search and selected regularized logistic regression. On the same 123 historical test records, it classified 97 correctly, compared with 94 for the original support vector machine. Because I had used that test set before, I treat the result as a comparison on familiar data. I would need fresh records to estimate how well the model generalizes.

### Evaluating predictions and finding patterns

In [Attrition Studio](https://github.com/prajwal-purohit/HR-Attrition-RF), I checked a saved random forest against a baseline that predicted every employee would stay. The model achieved **87.07% accuracy**, barely above the baseline of 86.73%. The confusion matrix showed why the accuracy was misleading. The model identified only **2 of 39** employees who left. For this problem, I look at recall to measure how many departures the model catches and precision to see how often a predicted departure is correct.

I also check that saved models reproduce the results in my notebooks. When the original notebook and the saved random forest produced different predictions, I reran the evaluation with the saved preprocessor and model on the same split. I documented both results so readers can see exactly which figures describe the saved model.

For unsupervised learning, I applied [K-means clustering](https://github.com/prajwal-purohit/Data-Science-DataMites/blob/main/8.%20Machine%20Learning%20Expert/k%20-%20means%20clustering.ipynb) to iris measurements without using species labels. I compared cluster centers and plotted how the total distance from observations to their nearest centers changed as I added clusters. I then used the silhouette score to assess how clearly the three groups separated.

## GitHub activity

[![Public GitHub activity, including contributions over the past year, pull requests, forks and stars received, and repositories starred](assets/activity.svg)](https://github.com/prajwal-purohit?tab=overview)
