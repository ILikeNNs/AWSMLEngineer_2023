# Report: Predict Bike Sharing Demand with AutoGluon Solution
#### Lukasz Korona

## Initial Training
### What did you realize when you tried to submit your predictions? What changes were needed to the output of the predictor to submit your results?
No changes had to be done. However, there existed a risk of outputting negative predictions, which would not make any sense, as the minimum value for bike sharing demand is 0 and it can never be negative. In case negative predictions appeared, I would have to set them to 0, for which I attached an additional cell with proper code.

### What was the top ranked model that performed?
The top ranked model was a weighted ensemble at stack level of 3 (that's why the suffix is \_L3) with RMSE of around -53. The weighted ensemble models are implemented in AutoGluon according to this [article](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf). 
The top ranked model was closely followed by some tree based algorithms, including LightGBM and Random Forest.

Regardless, the quality of predictions was rather poor, as shown in the image below:

![firstiteration.jpg](img/firstiteration.jpg)

It seems that the model is capable only of differentiating between two phases of very low demand and high demand. This is in stark opposition to what the train dataset contains:

![traincount.jpg](img/traincount.jpg)

As a result, we need to keep working on our model to improve its performance.

## Exploratory data analysis and feature creation
### What did the exploratory analysis find and how did you add additional features?
As for the features used for training, several of them see to have Gaussian (or similar) distribution, that includes humidity and temperature features. Several of the features seemed to be very good candidates for categorization, especially season and weather. 

![initialhist.jpg](img/initialhist.jpg)

As for the features that were excluded from the training, they had a very long tail which is indicative of a different distribution (such as gamma). The dependent variable was also NOT a Gaussian distribution but something that had a very long right tail. What it means is that most of the demand values were rather low (between 0 and 250), however demand for bikes could go as high as 1000.

There was some very high correlation between specific features (especially temp and atemp), as seen in the picture below:
![corrmatrix.jpg](img/corrmatrix.jpg)
However, for tree-based models it is not such a big issue (since the tree-based model will tend to choose the split based on one of the correlated features).

Eventually, I decided to get rid of the datetime feature and instead replace it with four other features: month, dayofweek, day and hour. Moreover, certain features were transformed into categorical ones (weather and season). The histograms with new features look as below:
![secondhist.jpg](img/secondhist.jpg)

Before retraining the model, I also decided to add some more plots to see how the new features might affect the dependent variable. The plot for hour, which shows significant variation and impact on the dependent variable, is presented below:

![hourfeat.jpg](img/hourfeat.jpg)


### How much better did your model preform after adding additional features and why do you think that is?
In terms of RMSE, the model with added features performed considerably better; the Weighted Ensemble L3 had RMSE of -53 without the addition of new features. Currently it reached the value of -43.

The increase in quality of predictions also seems visible in the following chart: 
![seconditeration.jpg](img/seconditeration.jpg)

## Hyper parameter tuning
### How much better did your model perform after trying different hyper parameters?
After adding hyperparameters for three different algorithms: XGBoost, LightGBM and CatBoost the performance of the model decreased to the level below the initial model (lower RMSE = worse performance), however, the Kaggle score decreased (lower score = better performance).

### If you were given more time with this dataset, where do you think you would spend more time?
I would spend more time on feature engineering to make sure that I have done as much as possible in this domain. Moreover, as explained before, the dependent variable does not have a normal distribution, so I would try to change the objective to something that takes into account the long-tailedness of the 'count' distribution. In LightGBM, for example, I could change the objective in the hyperparameter dictionary so that the trees are trained to take into account non-normality of the dependent variable. 

Another option would be to add more time to training (600 seconds might not be enough).

### Create a table with the models you ran, the hyperparameters modified, and the kaggle score.
|model|hpo1|hpo2|hpo3|score|
|--|--|--|--|--|
|initial|default values|default values|default values|1.79350|
|add_features|default values|default values|default values|1.75414|
|hpo|GBM: {max depth: [3,10], min_data_in_leaf: [50,150], bagging_fraction: [0.8,0.9]}|CAT: {depth: [3,10], bagging_temperature: [0,2]}|XGB: {max_depth: [3,10], gamma: [0,10], eta: [0,1]}|1.70897|



### Create a line plot showing the top model score for the three (or more) training runs during the project.

![model_train_score.png](img/model_train_score.png)

### Create a line plot showing the top kaggle score for the three (or more) prediction submissions during the project.

![model_test_score.png](img/model_test_score.png)

## Summary
AutoGluon helped in prototyping the model very quickly. The slight increases in the Kaggle score mean that there is room for improvement in terms of the model's performance. Further feature engineering has to be done; more hyperparameter tuning as well as adjusting the loss function might also prove beneficial. The last thing that can also be done is increasing the time spent on training, since the default value of 600 seconds might be too low for any meaningful improvement.