"# heart-disease-project" 
## Heart-Disease-Project

https://github.com/mrdbourke/zero-to-mastery-ml/blob/master/section-3-structured-data-projects/end-to-end-heart-disease-classification.ipynb
https://github.com/mrdbourke/zero-to-mastery-ml/blob/master/section-3-structured-data-projects/end-to-end-heart-disease-classification-video.ipynb

##SETTING UP ENVIRONMENT:

STEPS:

1. install miniconda
https://www.anaconda.com/docs/getting-started/miniconda/install/windows-gui-install
2. open anaconda prompt
3. create a new project directory
4. Create the env using the environment.yml provided. Run below command

conda env create -f <file_name>

example : conda env create --prefix ./env -f C:\Users\akavety\Desktop\codefiles_ashish\codefiles_ML\sample_project\env.yml

5. Activate the env

conda activate <path>

example: conda activate C:\Users\akavety\Desktop\codefiles_ashish\codefiles_ML\sample_project\env

6. once the env is activated, Now run below to open your jupypter notebook

jupyter notebook

7. Browser tab will be opened. Create new notebook and follow along



#Predicting Heart Disease using Machine Learning:

This notebook will introduce some foundation machine learning and data science concepts by exploring the problem of heart disease classification.

For example, given a person's health characteristics, we're going to build a model to predict whether or not they have heart disease.

It is intended to be an end-to-end example of what a data science and machine learning proof of concept might look like.


#What is classification?

Classification involves deciding whether a sample is part of one class or another (binary classification).

If there are multiple class options, it's referred to as multi-class classification.

#Steps we'll cover:

1. Exploratory data analysis (EDA):	The process of going through a dataset and discovering more about it.
2. Model training:	Create model(s) to learn to predict a target variable based on other variables.
3. Model evaluation:	Evaluating a model's predictions using problem-specific evaluation metrics.
4. Model comparison:	Comparing several different models to find the best one.
5. Model hyperparameter tuning:	Once we've found a good model, can we tweak its hyperparameters to improve it?
6. Feature importance:	Since we're predicting the presence of heart disease, are there some features/characteristics that are more important for prediction?
7. Cross-validation:	If we do build a good model, can we be sure it will work on unseen data?
8. Reporting: what we've found	If we had to present our work, what would we show someone?


1. Going through the 6 step ML framework:

1.1 Problem Definition
In our case, the problem we will be exploring is binary classification (a sample can only be one of two things).

This is because we're going to be using a number of differnet features (pieces of information such as health characteristics) about a person to predict whether they have heart disease or not.

In a statement,

Given clinical parameters about a patient, can we predict whether or not they have heart disease?

1.2 What data are we using?
What you'll want to do here is dive into the data your problem definition is based on.

This may involve, sourcing data (if it doesn't already exist), defining different parameters, talking to experts about it and finding out what you should expect.

The original data came from the Cleveland database from UCI Machine Learning Repository.

Howevever, we've downloaded it in a formatted way from Kaggle.

The original database contains 76 attributes, but here only 14 attributes will be used. Attributes (also called features) are the variables what we'll use to predict our target variable.

Attributes and features are also referred to as independent variables and a target variable can be referred to as a dependent variable.

Note: We use the independent variable(s)to predict our dependent variable(s).

In our case, the independent variables are a patient's different medical attributes and the dependent variable is whether or not they have heart disease.

1.3 How will we evaluate our model?
An evaluation metric is something you usually define at the start of a project.

However, since machine learning is very experimental, it can change over time.

But to begin a project, you might say something like:

If we can reach 95% accuracy at predicting whether or not a patient has heart disease during the proof of concept, we'll pursure this project.

The reason this is helpful is it provides a rough goal for a machine learning engineer or data scientist to work towards.

Of course, as the project progresses and gets tested in the real world, you may have to adjust this goal/threshold.

1.4 Which features of the data will be important to us?
Features are different parts and characteristics of the data.

During this step, you'll want to start exploring what each portion of the data relates to and then create a reference you can use to look up later on.

One of the most common ways to do this is to create a data dictionary.

Heart Disease Data Dictionary
A data dictionary describes the data you're dealing with.

Not all datasets come with them so this is where you may have to do your research or ask a subject matter expert (someone who knows about the data) for more.

The following are the features we'll use to predict our target variable (heart disease or no heart disease).

Feature	Description	Example Values
age	Age in years	29, 45, 60
sex	1 = male; 0 = female	0, 1
cp	Chest pain type	0: Typical angina (chest pain), 1: Atypical angina (chest pain not related to heart), 2: Non-anginal pain (typically esophageal spasms (non heart related), 3: Asymptomatic (chest pain not showing signs of disease)
trestbps	Resting blood pressure (in mm Hg on admission to the hospital)	120, 140, 150
chol	Serum cholesterol in mg/dl	180, 220, 250
fbs	Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)	0, 1
restecg	Resting electrocardiographic results	0: Nothing to note, 1: ST-T Wave abnormality, 2: Left ventricular hypertrophy
thalach	Maximum heart rate achieved	160, 180, 190
exang	Exercise induced angina (1 = yes; 0 = no)	0, 1
oldpeak	ST depression (heart potentially not getting enough oxygen) induced by exercise relative to rest	0.5, 1.0, 2.0
slope	The slope of the peak exercise ST segment	0: Upsloping, 1: Flatsloping, 2: Downsloping
ca	Number of major vessels (0-3) colored by fluoroscopy	0, 1, 2, 3
thal	Thalium stress result	1: Normal, 3: Normal, 6: Fixed defect, 7: Reversible defect
target	Have disease or not (1 = yes; 0 = no)	0, 1
Note: No personal identifiable information (PPI) can be found in the dataset.

It's a good idea to save these to a Python dictionary or in an external file, so we can look at them later without coming back here.

2. Preparing the tools
At the start of any project, it's custom to see the required libraries imported in a big chunk (as you can see in the code cell below).

However, in practice, when starting on new projects you may import libraries as you go (because you don't know what you need ahead of time).

After you've spent a couple of hours working on your problem, you'll probably want to do some tidying up.

This is where you may want to consolidate every library you've used at the top of your notebook.

The libraries you use will differ from project to project. But there are a few which will you'll likely take advantage of during almost every structured data project.

pandas for data analysis.
NumPy for numerical operations.
Matplotlib/seaborn for plotting or data visualization.
Scikit-Learn for machine learning modelling and evaluation.
================================================================================
# Regular EDA and plotting libraries
# np is short for numpy
import numpy as np
# pandas is so commonly used, it's shortened to pd
import pandas as pd 

import matplotlib
import matplotlib.pyplot as plt
# seaborn gets shortened to sns
import seaborn as sns 

## Models
import sklearn 
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

## Model evaluators
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score

# from sklearn.metrics import plot_roc_curve # note: this was changed in Scikit-Learn 1.2+ to be "RocCurveDisplay" (see below)
# new in Scikit-Learn 1.2+
from sklearn.metrics import RocCurveDisplay 

# Print last updated
import datetime
print(f"Notebook last updated: {datetime.datetime.now()}\n")

# Print versions of libraries we're using (as long as yours are equal or greater than these, your code should work)
print(f"NumPy version: {np.__version__}")
print(f"pandas version: {pd.__version__}")
print(f"matplotlib version: {matplotlib.__version__}")
print(f"Scikit-Learn version: {sklearn.__version__}")
===================================================================================

-- Its possible you may receive errors related to seaborn library. Please install it in the notebook using below

!pip install seaborn


3. Loading the data

df = pd.read_csv("https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv")
# df = pd.read_csv("../data/heart-disease.csv") # Read from local directory, 'DataFrame' shortened to 'df'
df.shape # (rows, columns)

4. Data Exploration (exploratory data analysis or EDA)


==============================================
df.head()
df.tail()
df.info()
df.describe()
df.target.value_counts()
# checking counts of male and female
df.sex.value_counts()
# Compare target column with sex column
pd.crosstab(index=df.target, columns=df.sex)
==============================================


Once you've imported a dataset, the next step is to explore.

Or in formal terms, perform an Exploratory Data Analysis (EDA).

There's no set way of doing this.

But what you should be trying to do is become more and more familiar with the dataset.

Compare different columns to each other, compare them to the target variable.

Refer back to your data dictionary and remind yourself of what different columns mean.

One of my favourites is viewing 10-100 random samples of the data.

Our goal here is to become a subject matter expert on the dataset you're working with.

So if someone asks you a question about it, you can give them an explanation and when you start building models, you can sound check them to make sure they're not performing too well (overfitting and memorizing the data rather than learning generalizable patterns) or why they might be performing poorly (underfitting or not learning patterns in the data).

Since EDA has no real set methodolgy, the following is a short check list you might want to walk through:

What question(s) are you trying to solve (or prove wrong)?
What kind of data do you have and how do you treat different types?
What’s missing from the data and how do you deal with it?
Where are the outliers and why should you care about them?
How can you add, change or remove features to get more out of your data?

4.1 Comparing one feature to another
If you want to compare two columns to each other, you can use the function pd.crosstab(index, columns).

This is helpful if you want to start gaining an intuition about how your independent variables interact with your dependent variables.

Let's compare our target column with the sex column.

Remember from our data dictionary, for the target column, 1 = heart disease present, 0 = no heart disease.

And for sex, 1 = male, 0 = female.


4.2 Making our comparison visual
I'm going to introduce you to a motto I remind myself of whenever I'm exploring data.

Visualize, visualize, visualize! - The data explorer's motto.

This is because it's very helpful whenever you're dealing with a new dataset to visualize as much as you can to build up an idea of the dataset in your head.

And one of the best ways to create visualizations is to make plots (graphical representations of our data).

We can plot our pd.crosstab comparison by calling the plot() method and passing it a few parameters:

kind- The type of plot you want (e.g. "bar" for a bar plot).
figsize=(length, width) - How big you want it to be.
color=[colour_1, colour_2] - The different colours you'd like to use.
Different metrics are represented best with different kinds of plots.

=====================================================================================================
# comparing sex and target
# Create a plot
pd.crosstab(df.target, df.sex).plot(kind="bar", figsize=(10,6), color=["salmon", "lightblue"])

# Add some attributes to it
plt.title("Heart Disease Frequency vs Sex")
plt.xlabel("0 = No Disease, 1 = Disease")
plt.ylabel("Amount")
plt.legend(["Female", "Male"])
plt.xticks(rotation=0); # keep the labels on the x-axis vertical


# comparing age and max heart rate with target
# Create another figure
plt.figure(figsize=(10,6))

# Start with positve examples
plt.scatter(df.age[df.target==1], 
            df.thalach[df.target==1], 
            c="salmon") # define it as a scatter figure

# Now for negative examples, we want them on the same plot, so we call plt again
plt.scatter(df.age[df.target==0], 
            df.thalach[df.target==0], 
            c="lightblue") # axis always come as (x, y)

# Add some helpful info
plt.title("Heart Disease in function of Age and Max Heart Rate")
plt.xlabel("Age")
plt.legend(["Disease", "No Disease"])
plt.ylabel("Max Heart Rate");

#comparing chest pain type to target
# Create a new crosstab and base plot
pd.crosstab(df.cp, df.target).plot(kind="bar", 
                                   figsize=(10,6), 
                                   color=["lightblue", "salmon"])

# Add attributes to the plot to make it more readable
plt.title("Heart Disease Frequency Per Chest Pain Type")
plt.xlabel("Chest Pain Type")
plt.ylabel("Frequency")
plt.legend(["No Disease", "Disease"])
plt.xticks(rotation = 0);
=====================================================================================================



4.5 Correlation between independent variables
Finally, we'll compare all of the independent variables in one hit.

Why?

Because this may give an idea of which independent variables may or may not have an impact on our target variable.

We can do this using pd.DataFrame.corr() which will create a correlation matrix for us, in other words, a big table of numbers telling us how related each variable is the other.

A higher positive value means a potential positive correlation (increase) and a higher negative value means a potential negative correlation (decrease).

=============================================================
# Find the correlation between our independent variables
corr_matrix = df.corr()
corr_matrix 

# Let's make it look a little prettier
corr_matrix = df.corr()
plt.figure(figsize=(15, 10))
sns.heatmap(corr_matrix, 
            annot=True, 
            linewidths=0.5, 
            fmt= ".2f", 
            cmap="YlGnBu");
			
==============================================================


Remember, we do exploratory data analysis (EDA) to start building an intuition of the dataset.

What have we learned so far?

Aside from our baseline estimate using sex, the rest of the data seems to require a bit more exploration before we draw any conclusions.

So what we'll do next is model driven EDA, meaning, we'll use machine learning models to drive our next questions.

A few extra things to remember:

Not every EDA will look the same, what we've seen here is an example of what you could do for structured, tabular dataset.
You don't necessarily have to do the same plots as we've done here, there are many more ways to visualize data, I encourage you to look at more.
Quite often, we'll want to find:
Distributions - What's the spread of the data? We can do this with pd.DataFrame.hist(column="target_column").
Missing values - Is our data missing anything? Why might this be the case and will this affect us going forward? We can do this with pd.DataFrame.info() or pd.isnull().
Outliers - Are there any samples that lay quite far outside the rest of our data's distributions? How might these affect the data going forward?
With this being said, let's build some models!


5. Modeling
We've explored the data, now we'll try to build a machine learning model to be able to predict our target variable based on the 13 independent variables.

Remember our problem?

Given clinical parameters about a patient, can we predict whether or not they have heart disease?

That's what we'll be trying to answer.

And remember our evaluation metric?

If we can reach 95% accuracy at predicting whether or not a patient has heart disease during the proof of concept, we'll pursure this project.


We're trying to predict our target variable using all of the other variables.

To do this, we'll split the target variable from the rest.

We can do this by creating:

X - Our features (all variables except the target column) using pd.DataFrame.drop(labels="target").
y - Our target variable using df.target.to_numpy() (this will extract the target column as a NumPy array).

======================================================
# Everything except target variable
X = df.drop(labels="target", axis=1)

# Target variable
y = df.target.to_numpy()
======================================================


5.1 Creating a training and test split
Now comes one of the most important concepts in machine learning, creating a training/test split.

This is where we'll split our data into a training set and a test set.

We'll use our training set to train our model and our test set to evaluate it.

All the samples in the training set must be separate from those in the test set (and vice versa).

In short:

Training set (often 70-80% of total data) - Model learns patterns on this dataset to hopefully be able to predict on similar but unseen samples.
Testing set (often 20-30% of total data) - Trained model gets evaluated on these unseen samples to see how the patterns learned from the training set may perform on future unseen samples (e.g. when used in an application or production setting). However, performance on the test set is not guaranteed in the real world.
Why not use all the data to train a model?
Let's say you wanted to take your model into the hospital and start using it on patients.

How would you know how well your model goes on a new patient not included in the original full dataset you had?

This is where the test set comes in.

It's used to mimic taking your model to a real environment as much as possible.

And it's why it's important to never let your model learn from the test set, it should only be evaluated on it.

To split our data into a training and test set, we can use Scikit-Learn's sklearn.model_selection.train_test_split() and feed it our independent and dependent variables (X & y).



=============================================================================
# Random seed for reproducibility (since train_test_split is random by default, setting the seed will create reproducible splits)
np.random.seed(42)

# Split into train & test set
X_train, X_test, y_train, y_test = train_test_split(X, # independent variables 
                                                    y, # dependent variable
                                                    test_size = 0.2) # percentage of data to use for test set
===============================================================================

The test_size parameter is used to tell the train_test_split() function how much of our data we want in the test set.

A rule of thumb is to use 80% of your data to train on and the other 20% to test on.

For our problem, a train and test set are enough. But for other problems, you could also use a validation (train/validation/test) set or cross-validation


5.2 Choosing a model
Now we've got our data prepared, we can start to fit models.

In the modern world of machine learning, there are many potential models we can choose from.

Rather than trying every potential model, it's often good practice to try a handful and see how they go.

We'll start by trying the following models and comparing their results.

Logistic Regression - sklearn.linear_model.LogisticRegression()
K-Nearest Neighbors - sklearn.neighbors.KNeighboursClassifier()
RandomForest - sklearn.ensemble.RandomForestClassifier()
Why these?
If we look at the Scikit-Learn algorithm machine learning model map, we can see we're working on a classification problem and these are the algorithms it suggests (plus a few more).

https://scikit-learn.org/stable/machine_learning_map.html


=====================================================================================
# Put models in a dictionary
models = {"KNN": KNeighborsClassifier(),
          "Logistic Regression": LogisticRegression(max_iter=100), # Note: if you see a warning about "convergence not reached", you can increase `max_iter` until convergence is reached
          "Random Forest": RandomForestClassifier()}

# Create function to fit and score models
def fit_and_score(models, X_train, X_test, y_train, y_test):
    """
    Fits and evaluates given machine learning models.
    models : a dict of different Scikit-Learn machine learning models
    X_train : training data
    X_test : testing data
    y_train : labels assosciated with training data
    y_test : labels assosciated with test data
    """
    # Random seed for reproducible results
    np.random.seed(42)
    # Make a list to keep model scores
    model_scores = {}
    # Loop through models
    for name, model in models.items():
        # Fit the model to the data
        model.fit(X_train, y_train)
        # Evaluate the model and append its score to model_scores
        model_scores[name] = model.score(X_test, y_test)
    return model_scores
	
	
model_scores = fit_and_score(models=models,
                             X_train=X_train,
                             X_test=X_test,
                             y_train=y_train,
                             y_test=y_test)
model_scores



{'KNN': 0.6885245901639344,
 'Logistic Regression': 0.8852459016393442,
 'Random Forest': 0.8360655737704918}
=============================================================================================	

6. Hyperparameter tuning and cross-validation

EVALUATING AND IMPROVING OUR MODEL:

1. Hyperparameter tuning	Many machine learning models have a series of settings/dials you can turn to dictate how they perform. Changing these values may increase or decrease model performance. The practice of figuring out the best settings for a model is called hyperparameter tuning.
2. Feature importance	If there are a large amount of features we're using to make predictions, do some have more importance than others? For example, for predicting heart disease, which is more important, sex or age?
3. Confusion matrix	Compares the predicted values with the true values in a tabular way, if 100% correct, all values in the matrix will be top left to bottom right (diagnol line).
4. Cross-validation	Splits your dataset into multiple versions of training and test sets and trains/evaluations your model on each different version. This ensures that your evaluation metrics are across several different splits of data rather than a single split (if it was only a single split, you might get lucky and get better than usual results, the same for the reverse, if you get a poor split, you might find your metrics lower than they should be).
5. Precision	A common classification evaluation metric. Measures the proportion of true positives over total number of samples. Higher precision leads to fewer false positives.
6. Recall | A common classification evaluation metric. Measures the proportion of true positives over total number of true positives and false negatives. Higher recall leads to fewer false negatives. | | F1 score | Combines precision and recall into one metric. 1 is best, 0 is worst. | | Classification report | Sklearn has a built-in function called classification_report() which returns some of the main classification metrics such as precision, recall and f1-score. | | ROC Curve | Receiver Operating Characterisitc is a plot of true positive rate versus false positive rate. A perfect curve will follow the left and top border of a plot. | | Area Under Curve (AUC) | The area underneath the ROC curve. A perfect model achieves a score of 1.0. |

PLAN:

Tune model hyperparameters, and see which performs best
Perform cross-validation
Plot ROC curves
Make a confusion matrix
Get precision, recall and F1-score metrics
Find the most important model features

6.1 Tune KNeighborsClassifier (K-Nearest Neighbors or KNN) by hand
There are several hyperparameters we can tune for the K-Nearest Neighbors (KNN) algorithm (or sklearn.neighbors.KNeighborsClassifier).

But for now, let's start with one, the number of neighbors.

The default is 5 (n_neigbors=5).

What are neighbours?

Well, imagine all our different samples on one graph like the scatter graph several cells above.

KNN works by assuming dots which are closer together belong to the same class.

If n_neighbors=5 then it assume a dot with the 5 closest dots around it are in the same class.

We've left out some details here like what defines close or how distance is calculated but I encourage you to research them by going through the documentation.

For now, let's try a few different values of n_neighbors and test how the results go.

6.1 Tune KNeighborsClassifier (K-Nearest Neighbors or KNN) by hand
There are several hyperparameters we can tune for the K-Nearest Neighbors (KNN) algorithm (or sklearn.neighbors.KNeighborsClassifier).

But for now, let's start with one, the number of neighbors.

The default is 5 (n_neigbors=5).

What are neighbours?

Well, imagine all our different samples on one graph like the scatter graph several cells above.

KNN works by assuming dots which are closer together belong to the same class.

If n_neighbors=5 then it assume a dot with the 5 closest dots around it are in the same class.

We've left out some details here like what defines close or how distance is calculated but I encourage you to research them by going through the documentation.

For now, let's try a few different values of n_neighbors and test how the results go.

================================================================================================
# Create a list of train scores
train_scores = []

# Create a list of test scores
test_scores = []

# Create a list of different values for n_neighbors
neighbors = range(1, 21) # 1 to 20

# Setup algorithm
knn = KNeighborsClassifier()

# Loop through different neighbors values
for i in neighbors:
    knn.set_params(n_neighbors = i) # set neighbors value
    
    # Fit the algorithm
    knn.fit(X_train, y_train)
    
    # Update the training scores
    train_scores.append(knn.score(X_train, y_train))
    
    # Update the test scores
    test_scores.append(knn.score(X_test, y_test))

plt.plot(neighbors, train_scores, label="Train score")
plt.plot(neighbors, test_scores, label="Test score")
plt.xticks(np.arange(1, 21, 1))
plt.xlabel("Number of neighbors")
plt.ylabel("Model score")
plt.legend()

print(f"Maximum KNN score on the test data: {max(test_scores)*100:.2f}%")
==================================================================================================

Looking at the graph, n_neighbors = 11 seems best.

Even knowing this, the KNN's model performance didn't get near what LogisticRegression or the RandomForestClassifier did.

Because of this, we'll discard KNN and focus on the other two.

We've tuned KNN by hand but let's see how we can LogisticsRegression and RandomForestClassifier using RandomizedSearchCV.

Instead of us having to manually try different hyperparameters by hand, RandomizedSearchCV tries a number of different combinations, evaluates them and saves the best.

6.2 Tuning models with with RandomizedSearchCV
Reading the Scikit-Learn documentation for LogisticRegression, we find there's a number of different hyperparameters we can tune.

The same for RandomForestClassifier.

Let's create a hyperparameter grid (a dictionary of different hyperparameters) for each and then test them out.

Note: Be careful creating a hyperparameter dictionary for tuning as if there are typos in the keys of the dictionary, you will find that your code hyperparameter tuning code will produce errors.



=====================================================================================================
# Different LogisticRegression hyperparameters
log_reg_grid = {"C": np.logspace(-4, 4, 20),
                "solver": ["liblinear"]}

# Different RandomForestClassifier hyperparameters
rf_grid = {"n_estimators": np.arange(10, 1000, 50),
           "max_depth": [None, 3, 5, 10],
           "min_samples_split": np.arange(2, 20, 2),
           "min_samples_leaf": np.arange(1, 20, 2)}
		   
%%time

# Setup random seed
np.random.seed(42)

# Setup random hyperparameter search for LogisticRegression
rs_log_reg = RandomizedSearchCV(LogisticRegression(),
                                param_distributions=log_reg_grid,
                                cv=5,
                                n_iter=20,
                                verbose=True)

# Fit random hyperparameter search model
rs_log_reg.fit(X_train, y_train);

rs_log_reg.best_params_

######  {'solver': 'liblinear', 'C': np.float64(0.23357214690901212)}

rs_log_reg.score(X_test, y_test)

######  0.8852459016393442
========================================================================================================


# tuning random forest classifier

========================================================================================================
%%time 

# Setup random seed
np.random.seed(42)

# Setup random hyperparameter search for RandomForestClassifier
rs_rf = RandomizedSearchCV(RandomForestClassifier(),
                           param_distributions=rf_grid,
                           cv=5,
                           n_iter=20,
                           verbose=True)

# Fit random hyperparameter search model
rs_rf.fit(X_train, y_train);

# Find the best parameters
rs_rf.best_params_

###### {'n_estimators': np.int64(210),
 'min_samples_split': np.int64(4),
 'min_samples_leaf': np.int64(19),
 'max_depth': 3}

# Evaluate the randomized search random forest model
rs_rf.score(X_test, y_test)


######  0.8688524590163934
=============================================================================================================

6.3 Tuning a model with GridSearchCV
The difference between RandomizedSearchCV and GridSearchCV is:

sklearn.model_selection.RandomizedSearchCV searches over a grid of hyperparameters performing n_iter combinations (e.g. will explore random combinations of the hyperparameters for a defined number of iterations).
sklearn.model_selection.GridSearchCV will test every single possible combination of hyperparameters in the grid (this is a thorough test but can take quite a long time).


===============================================================================
%%time

# Different LogisticRegression hyperparameters
log_reg_grid = {"C": np.logspace(-4, 4, 20),
                "solver": ["liblinear"]}

# Setup grid hyperparameter search for LogisticRegression
gs_log_reg = GridSearchCV(LogisticRegression(),
                          param_grid=log_reg_grid,
                          cv=5,
                          verbose=True)

# Fit grid hyperparameter search model
gs_log_reg.fit(X_train, y_train);

# Check the best parameters
gs_log_reg.best_params_

# Evaluate the model
gs_log_reg.score(X_test, y_test)

######  0.8852459016393442

================================================================================


7. Evaluating a classification model, beyond accuracy

- ROC curve and AUC score	sklearn.metrics.RocCurveDisplay(), Note: This was previously sklearn.metrics.plot_roc_curve(), as of Scikit-Learn version 1.2+, it is sklearn.metrics.RocCurveDisplay().
- Confusion matrix	sklearn.metrics.confusion_matrix()
- Classification report	sklearn.metrics.classification_report()
- Precision	sklearn.metrics.precision_score()
- Recall	sklearn.metrics.recall_score()
- F1-score	sklearn.metrics.f1_score()


# Make preidctions on test data
y_preds = gs_log_reg.predict(X_test)

ROC Curve


=========================

# Before Scikit-Learn 1.2.0 (will error with versions 1.2+)
# from sklearn.metrics import plot_roc_curve 
# plot_roc_curve(gs_log_reg, X_test, y_test);

# Scikit-Learn 1.2.0 or later
from sklearn.metrics import RocCurveDisplay 

# from_estimator() = use a model to plot ROC curve on data
RocCurveDisplay.from_estimator(estimator=gs_log_reg, 
                               X=X_test, 
                               y=y_test); 
===============================


Confusion Matric


==================================
# Confusion Matrix

# Import Seaborn
import seaborn as sns
sns.set(font_scale=1.5) # Increase font size

def plot_conf_mat(y_test, y_preds):
    """
    Plots a confusion matrix using Seaborn's heatmap().
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    ax = sns.heatmap(confusion_matrix(y_test, y_preds),
                     annot=True, # Annotate the boxes
                     cbar=False)
    plt.xlabel("true label")
    plt.ylabel("predicted label")
    
plot_conf_mat(y_test, y_preds)
======================================


Classification Report

# Show classification report
print(classification_report(y_test, y_preds))


Cross Validation Scores

====================================================
# Import cross_val_score
from sklearn.model_selection import cross_val_score

# Instantiate best model with best hyperparameters (found with GridSearchCV)
clf = LogisticRegression(C=0.23357214690901212,
                         solver="liblinear")
						 


%%time

# Cross-validated accuracy score
cv_acc = cross_val_score(clf,
                         X,
                         y,
                         cv=5, # 5-fold cross-validation, this is the default
                         scoring="accuracy") # accuracy as scoring
cv_acc

========================================================





8. Feature importance
Feature importance is another way of asking, "Which features contribute most to the outcomes of the model?"

For our problem, trying to predict heart disease using a patient's medical characteristics, getting the feature importance is like asking "Which characteristics contribute most to a model predicting whether someone has heart disease or not?"

Because how each model finds patterns in data is slightly different, how a model judges how important those patterns are is different as well.

This means for each model, there's a slightly different way of finding which features were most important and in turn, the feature importance of one model won't necessarily reflect the feature importance of another.

You can usually find an example via the Scikit-Learn documentation or via searching for something like "MODEL TYPE feature importance", such as, "random forest feature importance".

Since we're using LogisticRegression, we'll look at one way we can calculate feature importance for it.

To do so, we'll use the coef_ attribute. Looking at the Scikit-Learn documentation for LogisticRegression, the coef_ attribute is the coefficient of the features in the decision function.

We can access the coef_ attribute after we've fit an instance of LogisticRegression.





9. Experimentation
We've completed all the metrics your boss requested!

You should be able to put together a great report containing a confusion matrix, and a handful of cross-validated metrics such as precision, recall and F1-score and you can even include which features contribute most to the model making a decision.

But after all this you might be wondering where step 6 in the framework is, experimentation.

Well the secret here is, as you might've guessed, the whole thing is experimentation.

From trying different models, to tuning different models to figuring out which hyperparameters were best.

What we've worked through so far has been a series of experiments.

And the truth is, we could keep going. But of course, things can't go on forever.

So by this stage, after trying a few different things, we'd ask ourselves did we meet the evaluation metric?

Remember we defined one in step 3.

If we can reach 95% accuracy at predicting whether or not a patient has heart disease during the proof of concept, we'll pursue this project.

In this case, we didn't.

The highest accuracy our model achieved was below 90%.





What next?
You might be wondering, what happens when the evaluation metric doesn't get hit?

Is everything we've done wasted?

No.

It means we know what doesn't work.

In this case, we know the current model we're using (a tuned version of sklearn.linear_model.LogisticRegression) along with our specific data set doesn't hit the target we set ourselves.

This is where step 6 comes into its own.

A good next step would be to discuss with your team or research on your own different options of going forward.

Could you collect more data? Across more patients with more features? This may take a while but in machine learning, more data is generally better.
Could you try a better model? If you're working with structured data, you might want to look into CatBoost or XGBoost.
Could you improve the current models (beyond what we've done so far)?
If your model is good enough, how would you export it and share it with others? (Hint: check out Scikit-Learn's documentation on model persistance)
The key here is to remember, your biggest restriction will be time.

Hence why it's paramount to minimise your time between experiments (if you can).

The more things you try, the more you figure out what doesn't work, the more you'll start to get a hang of what does.

And that's the whole nature of machine learning.
