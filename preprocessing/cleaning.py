import pandas as pd 
import re
df=pd.read_csv("C:\\Users\\dubba\\OneDrive\\Desktop\\Major projects\\Resume screening\\data\\Resume.csv")
print(df.head())
print(df.isna().sum())
df = df[["Resume_str", "Category"]]

df.rename(columns={"Resume_str":"Resume"},inplace=True)
def clean_text(text):
    text=text.lower()
    text=re.sub(r'\n',' ',text)
    text=re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
df["Resume"]=df['Resume'].apply(clean_text)
df["Resume"].fillna("")
df = df[df["Resume"].str.strip() != ""]
df.drop_duplicates(inplace=True)
df.to_csv("data\\cleaned_resumes.csv", index=False)
print("Success")
print("\nSample:\n", df.head())
print("\nCategory distribution:\n", df["Category"].value_counts())