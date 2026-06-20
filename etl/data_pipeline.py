import pandas as pd
def load_and_preprocess_data(path):
    df = pd.read_json(path, lines=True)
    # 查看前5行
    #print(df.head())

    # 查看列名
    #print(df.columns)

    # 查看数据基本信息
    #print(df.info())

    #print(df["category"].nunique()) 看类别个数

    # 检查每列缺失值数量（最重要）
    #print(df.isnull().sum())

    """查看缺失比例: print(df.isnull().mean())"""
    # 重复值
    #print(df.duplicated().sum())  # get 13 duplicates
    
    # 查看类别数量----类别不平衡
    #print(df["category"].value_counts())

    #duplicates = df[df.duplicated()]
    #remove duplicates
    df = df.drop_duplicates()
    #print(df.duplicated().sum())

    # ETL cleaning
    df["text"] = df["headline"] + " " + df["short_description"]
    df = df[["category", "text"]]

    #lowercase
    df["text"] = df["text"].str.lower()
    # remove punctuation
    df["text"] = df["text"].str.replace(r'[^\w\s]', '', regex=True)
    # remove extra whitespace
    df["text"] = df["text"].str.strip()

    return df


#Save processed data
#df.to_csv(
#    "data/processed/clean_news.csv",
#    index=False
#)
