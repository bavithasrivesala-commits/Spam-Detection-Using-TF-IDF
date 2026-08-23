import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
df=pd.read_csv('SMSSpamCollection',sep='\t',header=None)
print(df.dtypes)
print(df.shape)
print(df.isnull().sum())
df.columns=['label','message']
print(df['label'].value_counts())
y=df['label']
x=df['message']
vectorizer=TfidfVectorizer()
X=vectorizer.fit_transform(x)
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=MultinomialNB()
model.fit(x_train,y_train)
pre=model.predict(x_test)
print(pre)
acc=accuracy_score(y_test,pre)
print(acc)