# part-1-neural-network-analysis
## **Task 1: Dataset Understanding**

### 1. Number of Rows and Columns

Data Source - '**customer_churn_nn.csv**' provided in google drive.

The dataset contains **2000 rows** (customers) and **17 columns** (16 input features + 1 target variable).

### 2. Type of Input Features

The features consist of a mix of categorical, continuous, and discrete numerical variables:

* **Categorical (Text/Object):** `customer_id` (Identifier), `region`, `plan_type`, `contract_type`, `payment_method`.
* **Numerical (Continuous - Float):** `monthly_charges_inr`, `data_usage_gb`, `satisfaction_score`.
* **Numerical (Discrete - Integer):** `tenure_months`, `avg_login_days_per_month`, `support_tickets_last_90_days`, `payment_delay_days`, `last_complaint_days_ago`, `discount_percent`, `referral_count`, `autopay_enabled` (Binary 0/1).

### 3. Target Variable Description

* **Target Column:** `churn`
* **Type:** Integer (Binary)
* **Meaning:** Identifies whether a customer has canceled their service (`1` = Customer Churned) or continued using the service (`0` = Customer Retained).

### 4. Missing Value Check

A scan of the dataset reveals that there are **0 missing values** across all columns. The dataset is fully populated and clean in terms of nulls.

### 5. Basic Statistical Summary

Here are some key insights from the statistical distribution of the numerical features:

* **Tenure:** Customers have been with the company for an average of **25.3 months** (ranging from just 1 month to a maximum of 72 months).
* **Monthly Charges:** The average monthly charge is **~766 INR**, with a minimum of 255.45 INR and a maximum of 2156.52 INR.
* **Customer Satisfaction:** The average satisfaction score is **6.87** (on a scale typically up to 10), with the lowest recorded score being 1.0.
* **Data Usage:** Customers use around **90 GB** per month on average.
* **Support & Complaints:** Customers raise an average of **~2 support tickets** in a 90-day window, and the average time since their last complaint is about 46 days.

### 6. Distribution of the Target Variable

The target variable (`churn`) is distributed as follows:

* **Retained (0):** 1969 customers (**98.45%**)
* **Churned (1):** 31 customers (**1.55%**)

**Crucial Observation for Neural Network Training:** The dataset is **highly imbalanced**. Because 98.45% of the data points belong to class `0`, a basic neural network might simply learn to predict "0" for every customer and achieve 98.45% accuracy without actually learning how to identify churned customers. When we proceed to build the model, we will need to address this (e.g., using class weights, SMOTE, or adjusting the loss function).

========================================================


## **Task 2: Data Preprocessing.** 
I have processed the data and saved it as ready-to-use CSV files for the Neural Network.

### 1. Handling Missing Values

As verified in Task 1, there were **no missing values** (0 nulls across all columns). However, we did drop the `customer_id` column as it is purely an identifier and provides no predictive power for the network.

### 2. Encoding Categorical Columns

Neural networks only understand numbers, so we cannot feed text strings directly. I used **One-Hot Encoding** (`pd.get_dummies` with `drop_first=True`) for the categorical features: `region`, `plan_type`, `contract_type`, and `payment_method`.

* This expands these 4 columns into **13 binary (0/1) indicator columns**.
* Using `drop_first=True` avoids multicollinearity (the "dummy variable trap"), keeping the feature space as compact as possible.

### 3. Splitting the Dataset

I split the data into **Training (80%)** and **Testing (20%)** sets.

* **Stratification (`stratify=y`):** Because our target variable is highly imbalanced (only 1.55% churn), a random split could accidentally place zero churn instances into the test set. By stratifying, the 80/20 proportion of Churn vs. Retained is preserved perfectly in both datasets.
* **Train Set:** 1575 retained, 25 churned.
* **Test Set:** 394 retained, 6 churned.



### 4. Scaling / Normalizing Numerical Features

Neural Networks are highly sensitive to the scale of input data. Features with larger ranges (like `monthly_charges_inr` ranging up to 2156) can dominate the gradient updates, completely overpowering features with smaller ranges (like `support_tickets_last_90_days` ranging up to 8).

* I applied **Standardization** (`StandardScaler`) to shift the distribution of each feature so it has a **mean of 0** and a **standard deviation of 1**.
* **Important detail:** The scaler was *fitted* only on the training data (`fit_transform`) and then simply *applied* to the test data (`transform`). This prevents "data leakage" from the test set into the training phase.

### Final Processed Shape

After preprocessing, the dataset shape was transformed:

* **X_train:** 1600 rows × 24 columns
* **X_test:** 400 rows × 24 columns

*Note: The processed datasets have been saved internally as `X_train.csv`, `X_test.csv`, `y_train.csv`, and `y_test.csv` for the next tasks.*

=======================================================

## **Task 3: Neural Network Model Building**.

I have successfully built and trained a feed-forward neural network using TensorFlow/Keras. Because your dataset is highly imbalanced (only 1.55% churn), I applied **Class Weights** during training. This forces the network to penalize mistakes made on the minority "Churn" class much more heavily (a factor of ~32x) than the majority "Retained" class.

### 1. Network Architecture

The model consists of the following layers:

* **Input Layer (Implicit):** Accepts the 24 preprocessed features for each customer.
* **Hidden Layer 1:** 16 neurons using the **ReLU** (Rectified Linear Unit) activation function. ReLU is standard because it helps the network learn non-linear relationships without suffering from vanishing gradients.
* **Hidden Layer 2:** 8 neurons, also using **ReLU**.
* **Output Layer:** 1 single neuron using the **Sigmoid** activation function. Sigmoid compresses the final output into a probability score between 0 and 1. If the output is $> 0.5$, we predict Churn (1); otherwise, Retained (0).

### 2. Compilation Strategy

* **Loss Function:** `binary_crossentropy`. This is the mathematical standard for binary classification. It measures the distance between the true label (0 or 1) and the predicted probability (e.g., 0.85).
* **Optimizer:** `Adam` (Adaptive Moment Estimation). Adam acts as the "stepper." Instead of using a fixed learning rate, Adam dynamically adjusts how fast the network learns based on the gradients, making training faster and more reliable.

### 3. How the Neural Network Learns (The Training Loop)

During the `model.fit()` process over the 15 epochs, the network repeatedly executed a 4-step cycle to learn from the data:

1. **Forward Pass (Making a Guess):** The 24 features of a customer (e.g., tenure, monthly charges) enter the network. They are multiplied by the initialized *weights*, summed up with a *bias* term, and passed through the ReLU and Sigmoid activation functions. The final output is a probability—for example, the network guesses `0.2` (20% chance of churn).
2. **Loss Calculation (Measuring the Error):**
The network checks reality. If the customer *actually* churned (True label = `1`), the network made a bad guess (`0.2`). The **Binary Crossentropy** loss function calculates an "error score" representing how wrong this guess was.
3. **Backpropagation (Finding the Blame):**
The network works backward from the output layer to the input layer using calculus (the chain rule). It calculates the *gradient*—which essentially tells the network: *"Which specific weights and biases in the hidden layers were most responsible for this error?"*
4. **Parameter Update (Adjusting the Brain):**
The **Adam Optimizer** steps in. Using the gradients calculated in step 3, it slightly adjusts the weights and biases. Next time the network sees a similar customer, it will predict a slightly higher probability (e.g., `0.3`) instead of `0.2`.

### 4. Evaluation Results

On the unseen 20% test data, the model achieved:

* **Accuracy:** ~80%
* **Recall (Sensitivity):** 50%

**Interpretation:** An 80% accuracy might seem lower than a naive guess (which would yield 98.45% just by guessing "0"), but our *Recall* metric is the crucial part. The network successfully identified 50% of the actual churners in the test set. If we had skipped using class weights, the model would likely have an accuracy of 98.45% but a Recall of 0% (meaning it would fail to identify a single churning customer).

============================================

## **Task 4: Training and Evaluation**. 
At the top of my response, you will see two generated plots:

1. **Model Loss and Accuracy Over Epochs:** Shows how the model improved over time.
2. **Confusion Matrix:** Shows exactly how many predictions were right and wrong for each class.

### 1. Overall Accuracy and Loss

![Confusion Matrix](Results/training_history.png)   

* **Training Data:** Accuracy = 83.44% | Loss = 0.3302
* **Testing Data:** Accuracy = 83.00% | Loss = 0.3460

**Interpretation:** The accuracy between the training and testing sets is almost identical. This means the model **generalized well** to unseen data and did not overfit.

### 2. The Accuracy Trap (Why Overall Accuracy Isn't Enough)

An 83% accuracy might look decent, but remember: 98.45% of the customers in this dataset did not churn. If our model were entirely useless and just predicted "Retained" for every single person, it would achieve 98.45% accuracy!

Because we forced the model to learn about the minority "Churn" class by using **Class Weights**, the overall accuracy dropped to 83%, but the model *actually learned how to find churners*. We must look at the Confusion Matrix and Classification Report to understand its true performance.

### 3. Confusion Matrix Breakdown

Out of the 400 customers in the test set, here is what the model predicted:

![Confusion Matrix](Results/confusion_matrix.png)   

* **True Negatives (327):** Customers who stayed, and the model correctly predicted they would stay.
* **False Positives (67):** Customers who stayed, but the model incorrectly flagged them as "at risk of churning."
* **True Positives (5):** Customers who actually churned, and the model correctly successfully caught them.
* **False Negatives (1):** Customers who actually churned, but the model entirely missed them.

### 4. Classification Report Metrics

* **Recall (Churned): 83%** * *Meaning:* Out of all the people who actually churned (6 people), the model successfully identified 5 of them (83%). **This is the most important metric for this business problem.**
* **Precision (Churned): 7%**
* *Meaning:* Out of the 72 people the model *predicted* would churn (67 false + 5 true), only 7% actually did.



### Conclusion

By using a Neural Network with balanced class weights, we built a highly sensitive **"early warning system"**.

While the model has a high False Positive rate (it falsely flags quite a few retained customers as potential churners), **it successfully catches 83% of the actual churners**. In a real business scenario, this is highly desirable: it is much cheaper to accidentally send a promotional discount to a customer who wasn't going to leave (False Positive) than it is to completely lose a high-value customer because the model failed to predict their churn (False Negative).

================================================
## **Task 5: Hyperparameter Experimentation**

I have run a series of hyperparameter experiments directly on your provided `customer_churn_nn.csv` dataset. I trained an Artificial Neural Network (Multi-Layer Perceptron) using various architectures and parameters.

Results are captured in [model_comparision_table.csv](Results/model_comparision_table.csv)


### Analysis of the Configurations

1. **Experiment 1 (Baseline)**:
Using a standard setup (2 layers, 64 neurons, ReLU), the model perfectly memorized the training set (100% accuracy) but generalized fairly well with a 97.50% test accuracy. The gap between train and test indicates slight overfitting.
2. **Experiment 2 (High Capacity)**:
Increasing the network to 4 hidden layers and 128 neurons per layer barely increased test performance (97.75%). For this dataset, building a massive network didn't yield significant improvements and only cost more computational power.
3. **Experiment 3 (Fast Learning & Tanh)**:
Increasing the learning rate to `0.01` and widening the batch size to `128` (along with using a `Tanh` activation) caused a slight drop in testing accuracy (97.00%). A larger batch size and a faster learning rate caused the model to optimize too quickly, making it slightly worse at generalizing to unseen data.
4. **Experiment 4 (Shallow & Long Train)**:
By severely reducing the model complexity (only 1 hidden layer with 32 neurons), reducing the learning rate (`0.0005`), changing the activation to `Logistic` (Sigmoid), and tripling the epochs (`150`), the model hit the **best test accuracy (98.25%)**. Because it was a simpler model, it avoided overfitting (indicated by Train Accuracy dropping to 98.50%) and generalized significantly better to the test data.

===============================================
## **Task 6: Final Reflection**

Here is a clear and concise reflection addressing the four questions based on the concepts of neural networks and the experiments we ran in Task 5:

**1. What role do weights and biases play in the model?**
Weights and biases are the learnable parameters of a neural network. **Weights** determine the strength or importance of the connection between two neurons, deciding how much influence an input feature has on the output. **Biases** act like an intercept in a linear equation; they shift the activation function to the left or right, allowing the network to output non-zero values even when all input features are zero. Together, they allow the model to adjust and "learn" the optimal mapping from inputs to the correct outputs.

**2. Why is an activation function required?**
An activation function is required to introduce **non-linearity** into the network. If a neural network only applied weights and biases without an activation function, every layer would just be a linear transformation. No matter how many hidden layers the model had, it would mathematically collapse into a single-layer linear regression model. Activation functions (like ReLU, Tanh, or Sigmoid) allow the network to learn and approximate highly complex, non-linear patterns in the data (such as the nuanced behaviors of a churning customer).

**3. What happens when the learning rate is too high or too low?**

* **Too High:** The optimizer takes steps that are too large during gradient descent. This causes the model to overshoot the optimal solution (the global minimum), resulting in erratic performance, failure to converge, or even worsening accuracy (as seen slightly in Experiment 3).
* **Too Low:** The optimizer takes incredibly tiny steps. While it will likely converge, training becomes extremely slow and computationally expensive. Furthermore, a very small learning rate increases the risk of the model getting "stuck" in a sub-optimal local minimum rather than finding the best overall solution.

**4. Did your model show signs of underfitting or overfitting? Explain.**
The initial models in Task 5 (Baseline and High Capacity) showed clear signs of **mild overfitting**.

* **Explanation:** In Experiments 1 and 2, the training accuracy reached a perfect 100.00%, while the testing accuracy hovered around 97.50% - 97.75%. This gap indicates that the model's capacity was too large; it essentially "memorized" the exact noise and specifics of the training data rather than just learning general trends.
* **Resolution:** When we simplified the network to just 1 hidden layer with 32 neurons (Experiment 4), the training accuracy dropped to 98.50%, but the test accuracy *increased* to 98.25%. Shrinking the gap between training and testing performance proved that reducing model complexity successfully mitigated the overfitting.