# Smart Waste Classifier using Scikit-learn

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Step 1: Dataset
waste_items = [
    "banana peel", "apple core", "paper", "food waste", "leaves", "vegetable peel",
    "plastic bottle", "metal can", "glass jar", "cardboard box", "tin can", "newspaper",
    "battery", "chemical waste", "paint can", "medical syringe", "broken thermometer", "toxic waste"
]

labels = [
    "Biodegradable", "Biodegradable", "Biodegradable", "Biodegradable", "Biodegradable", "Biodegradable",
    "Recyclable", "Recyclable", "Recyclable", "Recyclable", "Recyclable", "Recyclable",
    "Hazardous", "Hazardous", "Hazardous", "Hazardous", "Hazardous", "Hazardous"
]

# Step 2: Vectorize the text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(waste_items)

# Step 3: Train the model
model = MultinomialNB()
model.fit(X, labels)

# Step 4: Predict new input
item = input("Enter a waste item: ")
item_vector = vectorizer.transform([item])
prediction = model.predict(item_vector)

# Step 5: Output
print("Predicted Category:", prediction[0])
if prediction[0] == "Biodegradable":
    print("This waste is eco-friendly ♻️")
elif prediction[0] == "Recyclable":
    print("This waste can be reused 🔁")
else:
    print("This waste is harmful ☠️")
