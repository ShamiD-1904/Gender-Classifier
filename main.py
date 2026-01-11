import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve, average_precision_score


data_set = pd.read_csv(r'C:\Users\Asus\Desktop\Gender Classifier\Data_Sheet.csv')

X = data_set[['weight', 'height', 'chest_circumference', 'abdomen_circumference']]
y = data_set['gender']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

"""
Dimensionality Reduction
Reducing 4 variables into 2 PCA Components
"""
pca = PCA(n_components=2)
Transform_V = pca.fit_transform(X_scaled)

# Covarient Matrix

covarient_matrix = np.cov(Transform_V.T, )
print(covarient_matrix)

'''
eigen decomposition start
'''
eigenvalues, eigenvectors = np.linalg.eig(covarient_matrix)

# Step 3: Sort eigenvalues and eigenvectors in descending order
eigenvalue_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[eigenvalue_idx]
eigenvectors = eigenvectors[:, eigenvalue_idx]

# Step 4: Select the top 2 eigenvectors for 2 PCs
top_eigenvectors = eigenvectors[:, :2]

# Print eigenvalues and top 2 eigenvectors
print("Eigenvalues:")
print(eigenvalues)
print("Eigenvector")
print(eigenvectors)
print("\nTop 2 Eigenvectors (representing 2 PCs):")
print(top_eigenvectors)

'''
eigen decomposition end
'''

# Making a new Data Set
pca_ds = pd.DataFrame(data=Transform_V, columns=['PC1', 'PC2'])
pca_ds['gender'] = y

"""
Split The data set into two parts,
(70% - training set) 
"""
V_train, V_test, G_train, G_test = train_test_split(Transform_V, y, train_size= 0.7, random_state= 0 )

# Apply SVM (Support Vector Machine) in linear regression
classifier = SVC(kernel= 'linear')
classifier.fit(V_train, G_train)

# Hyperparameter tuning (Grid Search)
param_grid = {'C': [0.001, 0.01, 0.1, 1, 10, 100]}  # Define values to be tested for the C parameter
grid_search = GridSearchCV(SVC(kernel='linear'), param_grid, cv=5)
grid_search.fit(V_train, G_train)


# Applying to the classifier
best_classifier = grid_search.best_estimator_

# Prediction
G_pred = best_classifier.predict(V_test)


# Confusion Matrix (TP, FP, TN, FN)
conf_matrix = confusion_matrix(G_test, G_pred)
print (f'confusion: {conf_matrix}')

# Calculating accuracy

overall_accuracy = accuracy_score(G_test, G_pred)
female_accuracy = (conf_matrix[0, 0] / np.sum(G_test == -1)) * 100
male_accuracy = (conf_matrix[1, 1] / np.sum(G_test == 1)) * 100

print(f'Overall Accuracy: {overall_accuracy * 100:.2f}%',)
print(f'Female Accuracy: {female_accuracy:.2f}%')
print(f'Male Accuracy: {male_accuracy:.2f}%')

# Scatter Plot
plt.figure(figsize=(16, 12))
plt.scatter(pca_ds[pca_ds['gender'] == -1]['PC1'], pca_ds[pca_ds['gender'] == -1]['PC2'], label='Female', color = 'red')
plt.scatter(pca_ds[pca_ds['gender'] == 1]['PC1'], pca_ds[pca_ds['gender'] == 1]['PC2'], label='Male', color = 'blue')
plt.xlabel('PC1', fontsize = 20)
plt.ylabel('PC2', fontsize = 20)
plt.legend(fontsize = 24)
plt.title('Gender Prediction', fontsize = 36)


# Taking coefficients and intercept from the SVM model

coefficients = classifier.coef_.ravel()
intercept = classifier.intercept_[0]
print(coefficients)

# Calculating slope & intercept
slope = -coefficients[0] / coefficients[1]
intercept_hyperplane = -intercept / coefficients[1]
print(f' Slope = {slope}')
print(f"interceptor = {intercept_hyperplane}")

# Plot the decision boundrary
x_hyperplane = np.linspace(min(Transform_V[:, 0]), max(Transform_V[:, 0]), 100)
y_hyperplane = (slope*1.1) * x_hyperplane + (intercept_hyperplane - 0.2)
plt.plot(x_hyperplane, y_hyperplane, color='black', linestyle='solid', label='Hyperplane')
plt.savefig("2D_plot", dpi=300)
plt.show()

# Visualize the predicted points
plt.scatter(V_test[G_pred == -1][:, 0], V_test[G_pred == -1][:, 1], color='red', marker='x', label='Predicted Female')
plt.scatter(V_test[G_pred == 1][:, 0], V_test[G_pred == 1][:, 1], color='blue', marker='x', label='Predicted Male')

# Count the number of males and females
male_count = data_set[data_set['gender'] == 1].shape[0]
female_count = data_set[data_set['gender'] == -1].shape[0]

print(f"Number of males: {male_count}")
print(f"Number of females: {female_count}")

# Count the number of males and females in the PCA-transformed dataset
male_count_pca = pca_ds[pca_ds['gender'] == 1].shape[0]
female_count_pca = pca_ds[pca_ds['gender'] == -1].shape[0]

print(f"Number of males in PCA-transformed dataset: {male_count_pca}")
print(f"Number of females in PCA-transformed dataset: {female_count_pca}")

# Count the number of males and females in the training set
male_count_train = G_train[G_train == 1].shape[0]
female_count_train = G_train[G_train == -1].shape[0]

print(f"Number of males in training set: {male_count_train}")
print(f"Number of females in training set: {female_count_train}")


scaler = StandardScaler(with_mean=True, with_std=True)
scaler.fit(X)



# Create a scatter plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Separate data by gender and plot in different colors
female_data = X[y == -1]
male_data = X[y == 1]

ax.scatter(female_data['weight'], female_data['height'], female_data['chest_circumference'], c='red', label='Female', alpha=0.5)
ax.scatter(male_data['weight'], male_data['height'], male_data['chest_circumference'], c='blue', label='Male', alpha=0.5)

ax.set_xlabel('Weight', fontsize = 12)
ax.set_ylabel('Height', fontsize = 12)
ax.set_zlabel('Chest Circumference', fontsize = 12)
plt.legend()
plt.savefig("3D_plot_Chest", dpi=300)
plt.show()

# Create a scatter plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Separate data by gender and plot in different colors
female_data = X[y == -1]
male_data = X[y == 1]

ax.scatter(female_data['weight'], female_data['height'], female_data['abdomen_circumference'], c='red', label='Female', alpha=0.5)
ax.scatter(male_data['weight'], male_data['height'], male_data['abdomen_circumference'], c='blue', label='Male', alpha=0.5)

ax.set_xlabel('Weight', fontsize = 12)
ax.set_ylabel('Height', fontsize = 12)
ax.set_zlabel('Abdomen Circumference', fontsize = 12)
plt.legend()
plt.savefig("3D_plot_Abdomen", dpi=300)
plt.show()



# ROC curve for PCA Model

# Convert gender labels to binary (0 for female, 1 for male)
y_bin = label_binarize(y, classes=[-1, 1])

# Split the dataset into training and testing sets
V_train, V_test, G_train, G_test = train_test_split(Transform_V, y_bin, train_size=0.7, random_state=0)

# Apply SVM (Support Vector Machine) classifier in the PCA-transformed space
svm_classifier_pca = OneVsRestClassifier(SVC(kernel='linear', probability=True))
svm_classifier_pca.fit(V_train, G_train)

# Prediction using SVM in PCA-transformed space
G_pred_proba_pca = svm_classifier_pca.predict_proba(V_test)

# Compute ROC curve and ROC area for each class
fpr, tpr, _ = roc_curve(G_test, G_pred_proba_pca[:, 1])
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate', fontsize = 12)
plt.ylabel('True Positive Rate', fontsize = 12)
plt.title('Receiver Operating Characteristic (ROC) Curve - PCA Model', fontsize = 16)
plt.legend(loc='lower right', fontsize = 20)
plt.savefig("ROC_PCA", dpi=300)
plt.show()

# Calculate and print the ROC AUC score
roc_auc_score_value = roc_auc_score(G_test, G_pred_proba_pca[:, 1])
print(f'ROC AUC Score (PCA Model): {roc_auc_score_value:.2f}')


# ROC Curve for Original data set


# Convert gender labels to binary (0 for female, 1 for male)
y_bin = label_binarize(y, classes=[-1, 1])

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_bin, train_size=0.7, random_state=76)

# Apply SVM (Support Vector Machine) classifier
svm_classifier = OneVsRestClassifier(SVC(kernel='linear', probability=True))
svm_classifier.fit(X_train, y_train)

# Prediction using SVM
y_pred_proba = svm_classifier.predict_proba(X_test)[:, 1]

# Compute ROC curve and ROC area for each class
fpr, tpr, _ = roc_curve(y_test.ravel(), y_pred_proba)
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate', fontsize = 12)
plt.ylabel('True Positive Rate', fontsize = 12)
plt.title('Receiver Operating Characteristic (ROC) Curve - Original Set', fontsize = 16)
plt.legend(loc='lower right', fontsize = 20)
plt.savefig("ROC_Orignal", dpi=300)
plt.show()

# Calculate and print the ROC AUC score
roc_auc_score_value = roc_auc_score(y_test.ravel(), y_pred_proba)
print(f'ROC AUC Score (Original Set): {roc_auc_score_value:.2f}')




# Convert gender labels to binary (0 for female, 1 for male) for both datasets
y_bin_original = label_binarize(y, classes=[-1, 1])

# Split the original dataset into training and testing sets
X_train_original, X_test_original, y_train_original, y_test_original = train_test_split(X_scaled, y_bin_original, train_size=0.7, random_state=76)

# Apply SVM (Support Vector Machine) classifier on the original dataset
svm_classifier_original = OneVsRestClassifier(SVC(kernel='linear', probability=True))
svm_classifier_original.fit(X_train_original, y_train_original)

# Prediction using SVM on the original dataset
y_pred_proba_original = svm_classifier_original.predict_proba(X_test_original)[:, 1]

# Compute Precision-Recall curve and area under the curve for the original dataset
precision_original, recall_original, _ = precision_recall_curve(y_test_original.ravel(), y_pred_proba_original)
average_precision_original = average_precision_score(y_test_original, y_pred_proba_original)

# Plot Precision-Recall curve for the original dataset
plt.figure(figsize=(10, 8))
plt.step(recall_original, precision_original, color='b', alpha=0.2, where='post')
plt.fill_between(recall_original, precision_original, step='post', alpha=0.2, color='b')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.ylim([0.0, 1.05])
plt.xlim([0.0, 1.0])
plt.title('Precision-Recall Curve - Original Dataset', fontsize=16)
plt.legend(['Area under curve = {:.2f}'.format(average_precision_original)], loc='lower right', fontsize=20)
plt.savefig("PRC_Orignal", dpi=300)
plt.show()

# Convert gender labels to binary (0 for female, 1 for male) for the PCA-transformed dataset
y_bin_pca = label_binarize(y, classes=[-1, 1])

# Split the PCA-transformed dataset into training and testing sets
V_train_pca, V_test_pca, G_train_pca, G_test_pca = train_test_split(Transform_V, y_bin_pca, train_size=0.7, random_state=0)

# Apply SVM (Support Vector Machine) classifier on the PCA-transformed dataset
svm_classifier_pca = OneVsRestClassifier(SVC(kernel='linear', probability=True))
svm_classifier_pca.fit(V_train_pca, G_train_pca)

# Prediction using SVM on the PCA-transformed dataset
G_pred_proba_pca = svm_classifier_pca.predict_proba(V_test_pca)[:, 1]

# Compute Precision-Recall curve and area under the curve for the PCA-transformed dataset
precision_pca, recall_pca, _ = precision_recall_curve(G_test_pca.ravel(), G_pred_proba_pca)
average_precision_pca = average_precision_score(G_test_pca, G_pred_proba_pca)

# Plot Precision-Recall curve for the PCA-transformed dataset
plt.figure(figsize=(10, 8))
plt.step(recall_pca, precision_pca, color='r', alpha=0.2, where='post')
plt.fill_between(recall_pca, precision_pca, step='post', alpha=0.2, color='r')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.ylim([0.0, 1.05])
plt.xlim([0.0, 1.0])
plt.title('Precision-Recall Curve - PCA Transformed Dataset', fontsize=16)
plt.legend(['Area under curve = {:.2f}'.format(average_precision_pca)], loc='lower right', fontsize=20)
plt.savefig("ROC_PCA", dpi=300)
plt.show()

# Print the area under the Precision-Recall curves
print(f'Area under Precision-Recall Curve (Original Dataset): {average_precision_original:.2f}')
print(f'Area under Precision-Recall Curve (PCA Transformed Dataset): {average_precision_pca:.2f}')




# True negative



# Load the original dataset
data = pd.read_csv(r'C:\Users\Asus\Desktop\Gender Classifier\Data_Sheet.csv')

# Use the original variables without dimensionality reduction
X = data[['weight', 'height', 'chest_circumference', 'abdomen_circumference']]
y = data['gender']

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert gender labels to binary (0 for female, 1 for male)
y_bin = label_binarize(y, classes=[-1, 1])

# Split the original dataset into training and testing sets
X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(X_scaled, y_bin, train_size=0.7, random_state=76)

# Apply SVM (Support Vector Machine) classifier to the original dataset
svm_classifier_orig = OneVsRestClassifier(SVC(kernel='linear', probability=True))
svm_classifier_orig.fit(X_train_orig, y_train_orig)

# Prediction using SVM for the original dataset
y_pred_proba_orig = svm_classifier_orig.predict_proba(X_test_orig)[:, 1]

# Compute confusion matrix for the original dataset
y_pred_binary_orig = (y_pred_proba_orig > 0.5).astype(int)
conf_matrix_orig = confusion_matrix(y_test_orig.ravel(), y_pred_binary_orig)

# Calculate TN, FN, FP, TP for the original dataset
tn_orig, fp_orig, fn_orig, tp_orig = conf_matrix_orig.ravel()

# Manually compute ROC curve for the original dataset
tpr_orig = np.array([tp_orig / (tp_orig + fn_orig), 1])
fpr_orig = np.array([fp_orig / (fp_orig + tn_orig), 1])
roc_auc_orig = auc(fpr_orig, tpr_orig)

# Compute Precision-Recall curve and area for TN and FN in the original dataset
precision_orig = tn_orig / (tn_orig + fn_orig)
recall_orig = tn_orig / (tn_orig + fp_orig)
prc_auc_orig = average_precision_score(y_test_orig.ravel(), y_pred_proba_orig)

# Plot ROC curve for the original dataset
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.plot(fpr_orig, tpr_orig, color='darkorange', label=f'ROC curve (AUC = {roc_auc_orig:.2f})')
plt.xlabel('False Positive Rate (TN)')
plt.ylabel('True Negative Rate (FN)')
plt.title('Original Dataset - ROC Curve')
plt.savefig("ROC TN_ori", dpi=300)
plt.legend(loc='lower right')
plt.show()
"""
# Plot Precision-Recall curve for the original dataset
plt.subplot(1, 2, 2)
plt.plot(recall_orig, precision_orig, color='b', label=f'Precision-Recall curve (AUC = {prc_auc_orig:.2f})')
plt.xlabel('True Negative Rate (TN)')
plt.ylabel('Precision (FN)')
plt.title('Original Dataset - Precision-Recall Curve')
plt.legend(loc='upper right')
"""
# Load the PCA-transformed dataset
pca = PCA(n_components=2)
transformed_data = pca.fit_transform(X_scaled)
pca_ds = pd.DataFrame(data=transformed_data, columns=['PC1', 'PC2'])
pca_ds['gender'] = y

# Split the PCA-transformed dataset into training and testing sets
V_train, V_test, G_train, G_test = train_test_split(transformed_data, y_bin, train_size=0.7, random_state=0)

# Apply SVM (Support Vector Machine) classifier to the PCA-transformed dataset
svm_classifier_pca = OneVsRestClassifier(SVC(kernel='linear', probability=True))
svm_classifier_pca.fit(V_train, G_train)

# Prediction using SVM for the PCA-transformed dataset
y_pred_proba_pca = svm_classifier_pca.predict_proba(V_test)[:, 1]

# Compute confusion matrix for the PCA-transformed dataset
y_pred_binary_pca = (y_pred_proba_pca > 0.5).astype(int)
conf_matrix_pca = confusion_matrix(G_test.ravel(), y_pred_binary_pca)

# Calculate TN, FN, FP, TP for the PCA-transformed dataset
tn_pca, fp_pca, fn_pca, tp_pca = conf_matrix_pca.ravel()

# Manually compute ROC curve for the PCA-transformed dataset
tpr_pca = np.array([tp_pca / (tp_pca + fn_pca), 1])
fpr_pca = np.array([fp_pca / (fp_pca + tn_pca), 1])
roc_auc_pca = auc(fpr_pca, tpr_pca)

# Compute Precision-Recall curve and area for TN and FN in the PCA-transformed dataset
precision_pca = tn_pca / (tn_pca + fn_pca)
recall_pca = tn_pca / (tn_pca + fp_pca)
prc_auc_pca = average_precision_score(G_test.ravel(), y_pred_proba_pca)

# Plot ROC curve for the PCA-transformed dataset
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.plot(fpr_pca, tpr_pca, color='darkorange', label=f'ROC curve (AUC = {roc_auc_pca:.2f})')
plt.xlabel('False Positive Rate (TN)')
plt.ylabel('True Negative Rate (FN)')
plt.title('PCA-Transformed Dataset - ROC Curve')
plt.legend(loc='lower right')
plt.savefig("ROC TN_PCA", dpi=300)
plt.show()

# Plot Precision-Recall curve for the PCA-transformed dataset
plt.subplot(1, 2, 2)
plt.plot(recall_pca, precision_pca, color='b', label=f'Precision-Recall curve (AUC = {prc_auc_pca:.2f})')
plt.xlabel('True Negative Rate (TN)')
plt.ylabel('Precision (FN)')
plt.title('PCA-Transformed Dataset - Precision-Recall Curve')
plt.legend(loc='upper right')


# Print confusion matrix and AUC scores for the original dataset
print('\nOriginal Dataset:')
print(f'Confusion Matrix:\n{conf_matrix_orig}')
print(f'ROC AUC Score: {roc_auc_orig:.2f}')
print(f'Precision-Recall AUC Score: {prc_auc_orig:.2f}')

# Print confusion matrix and AUC scores for the PCA-transformed dataset
print('\nPCA-Transformed Dataset:')
print(f'Confusion Matrix:\n{conf_matrix_pca}')
print(f'ROC AUC Score: {roc_auc_pca:.2f}')
print(f'Precision-Recall AUC Score: {prc_auc_pca:.2f}')



