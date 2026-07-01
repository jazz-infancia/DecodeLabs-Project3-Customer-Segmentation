import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
df = pd.read_csv("marketing_campaign.csv", sep="\t")

print("="*60)
print("CUSTOMER SEGMENTATION PROJECT")
print("="*60)

print("\nFirst 5 Records")
print(df.head())

print("\nDataset Shape :", df.shape)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())
plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()

df = df.dropna()
current_year = 2026
df["Age"] = current_year - df["Year_Birth"]
df.drop(["ID","Dt_Customer"], axis=1, inplace=True)
plt.figure(figsize=(8,5))

plt.hist(df["Income"], bins=30,
         color="skyblue",
         edgecolor="black")
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(8,5))

plt.hist(df["Age"], bins=25,
         color="orange",
         edgecolor="black")

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Customers")

plt.show()
encoder = LabelEncoder()

for column in df.select_dtypes(include="object").columns:
    df[column] = encoder.fit_transform(df[column])
sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.show()
scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)
pca = PCA(n_components=2)

pca_data = pca.fit_transform(scaled_data)

print("\nExplained Variance Ratio")

print(pca.explained_variance_ratio_)
plt.figure(figsize=(6,5))

plt.bar(
    ["PC1","PC2"],
    pca.explained_variance_ratio_,
    color=["steelblue","green"]
)

plt.ylabel("Variance Ratio")

plt.title("PCA Explained Variance")

plt.show()
wcss = []

for i in range(2,11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(pca_data)

    wcss.append(model.inertia_)
plt.figure(figsize=(7,5))
plt.plot(range(2,11), wcss, marker='o', linewidth=2)
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()
best_score = -1
best_k = 2

print("\nSilhouette Scores")

for k in range(2,11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(pca_data)

    score = silhouette_score(pca_data, labels)

    print(f"K = {k}  -->  Score = {score:.3f}")

    if score > best_score:
        best_score = score
        best_k = k

print("\nBest Number of Clusters :", best_k)
print("Best Silhouette Score   :", round(best_score,3))
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(pca_data)

df["Cluster"] = clusters
plt.figure(figsize=(8,6))

plt.scatter(
    pca_data[:,0],
    pca_data[:,1],
    c=clusters,
    cmap="Set2",
    s=45
)

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    color="black",
    marker="X",
    s=250,
    label="Centroids"
)

plt.title("Customer Segmentation using PCA + KMeans")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)
plt.show()
plt.figure(figsize=(7,5))

sns.countplot(
    x="Cluster",
    data=df,
    palette="Set2"
)

plt.title("Customers in Each Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.show()
print("\n")
print("="*60)
print("CLUSTER SUMMARY")
print("="*60)

summary = df.groupby("Cluster").mean(numeric_only=True)

print(summary)
print("\n")
print("="*60)
print("CUSTOMER PERSONAS")
print("="*60)

for cluster in summary.index:

    income = summary.loc[cluster,"Income"]
    wines = summary.loc[cluster,"MntWines"]
    web = summary.loc[cluster,"NumWebPurchases"]

    print(f"\nCluster {cluster}")

    if income > 60000:
        print("• High-income premium customers")
    elif income > 40000:
        print("• Middle-income regular customers")
    else:
        print("• Budget-conscious customers")

    if wines > 500:
        print("• High spending on wine products")

    if web > 5:
        print("• Frequently purchase online")
    else:
        print("• Prefer offline/store purchases")
print("\n")
print("="*60)
print("BUSINESS RECOMMENDATIONS")
print("="*60)

print("1. Offer premium products to high-income customers.")
print("2. Provide discount coupons to budget customers.")
print("3. Increase online campaigns for frequent web buyers.")
print("4. Recommend personalized products for each cluster.")
print("5. Launch loyalty programs for premium customers.")

print("\n")
print("="*60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*60)