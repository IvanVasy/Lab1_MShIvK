import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# 1. The Basics

train=pd.read_csv(r'input/titanic/train.csv')
df=train.copy()

df.head()

df.tail()

df.shape

df.columns

df.index

df['Pclass'].value_counts()

df.describe()

# 2. Creating DataFrame

df_empty=pd.DataFrame()
df_empty.head()

student_dict={'Name':['A','B','C'],'Age':[24,18,17],'Roll':[1,2,3]}
df_student=pd.DataFrame(student_dict).reset_index(drop=True) # without this adds an additional index column in df
df_student.head()

# 3. Treating null values

df.head()

df.isnull().sum()

df['Age'].isnull().sum()

df['Age'].fillna(df['Age'].mean(),inplace=True)
df['Age'].isnull().sum()

df['Sex'].fillna(df['Sex'].mode(),inplace=True)
df['Sex'].isnull().sum()

# 4. Modify/Add new column(s).

df.head()

df['Sex']=df['Sex'].map({"male":'0',"female":"1"})
df.head()

df['last_name']=df['Name'].apply(lambda x: x.split(',')[0])
df['first_name']=df['Name'].apply(lambda x: ' '.join(x.split(',')[1:]))
df.head()

df['Thrid&Men']=df.apply(lambda row: int(row['Pclass']==3 and row['Sex']=="0"),axis=1)
df.head()

def findAgeGroup(age):
    if age<18:
        return 1
    elif age>=18 and age<40:
        return 2
    elif age>=40 and age<60:
        return 3
    else:
        return 4
df['Age_group']=df['Age'].apply(lambda x: findAgeGroup(x))
df.head()

# 5. Deleting columns

df.head()

df=df.drop(['PassengerId'],axis=1)
df.head()

# 6. Renaming columns

df=df.rename(columns={'Sex':'Gender','Name':'Full Name','last_name':'Surname','first_name':'Name'})
df.head()

# 7.i Slicing DataFrame

df.head()

df_third_class=df[df['Pclass']==3].reset_index(drop=True)
df_third_class.head()

df_aged=df[(df['Age']>60) & (df['Gender']=="1")]
df_aged.head()

df1=df[['Age','Pclass','Gender']]
df1.head()

numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
df_num = df.select_dtypes(include=numerics)
df_num.head()

df_cat=df.select_dtypes(include=['object'])
df_cat.head()

# 7.ii Slicing using iloc and loc

df.head()

df_sub1=df.iloc[0:100,:]
df_sub1.head()

df_sub2=df.iloc[:250,[1,8]]
df_sub2.head()

df.head()

df_sub3=df.loc[:500,:]
df_sub4=df.loc[(df['Age']>50),['Gender','Age']]
df_sub4.head()

# 8. Adding a row

df.head()

row=dict({'Age':24,'Full Name':'Peter','Survived':'Y'})
df=df._append(row,ignore_index=True)
df.tail()

df.loc[len(df.index)]=row
df.tail()

# 9. Dropping row(s)

df=df.drop(df.index[-1],axis=0)
df.head()

# 10. Sorting

df.head()

df=df.sort_values(by=['Age'],ascending=False)
df.head()

# 11. Joins

sno=[i+1 for i in range(100)]
marks=np.random.randint(100,size=100)
print(len(marks))
marks_df=pd.DataFrame({'Sno':sno,'Marks':marks})
marks_df.head()

sno=[i+1 for i in range(100)]
age=np.random.randint(100,size=100)
print(len(marks))
age_df=pd.DataFrame({'Sno':sno,'Age':age})
age_df.head()

cross_join=pd.merge(marks_df,age_df,how='cross')
print(cross_join.shape)
cross_join.head()

inner_join=pd.merge(age_df,marks_df,how='inner',on='Sno')
print(inner_join.shape)
inner_join.head()

age_df.loc[len(age_df.index)]={'Sno':101,'Age':23}
age_df.loc[len(age_df.index)]={'Sno':102,'Age':27}
age_df.loc[len(age_df.index)]={'Sno':104,'Age':29}
age_df.loc[len(age_df.index)]={'Sno':103,'Age':32}
age_df.loc[len(age_df.index)]={'Sno':105,'Age':53}
left_join=pd.merge(age_df,marks_df,how='left',on='Sno')
print(left_join.shape)
left_join.tail()

right_join=pd.merge(marks_df,age_df,how='right',on='Sno')
print(right_join.shape)
right_join.tail()

marks_df.loc[len(marks_df.index)]={'Sno':106,'Marks':79}
marks_df.tail()

out_join=pd.merge(marks_df,age_df,how='outer',on='Sno')
print(out_join.shape)
out_join.tail(10)

# 12. Groupby

df.head()

groups=df.groupby(['Pclass'])
groups.get_group(1)

df_grp1=df.groupby(['Pclass'])
df_grp1['Age'].mean()

df_grp1['Age'].min()

df_grp1['Age'].count()

df=train.copy()
df.head()

df_grp2=df.groupby(['Pclass']).agg({'Age':lambda x: np.mean(x)})
df_grp2.head()

df_grp3=df.groupby(['Pclass']).agg({'Age':'min'}).rename(columns={'Age':'Min Age'})
df_grp3.head()

df_grp4=df.groupby(['Pclass']).agg({'Name':lambda x:', '.join(x)})
df_grp4.head()

df.head()

df_grp5=df.groupby(['Pclass']).agg({'Age':['max','min']})
df_grp5.head()