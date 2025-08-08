import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def load_data():
    df=pd.read_csv("residential_energy_usage.csv",parse_dates=["Date"])
    df=df.sort_values("Date").drop_duplicates("Date")
    df["Days"]=df["Date"].dt.day_name()
    return df

def train_model(df):
    df["Datess"]=df["Date"].dt.dayofyear
    x=df[["Datess"]]
    y=df["Appliance_Usage_kWh"]
    ml=LinearRegression()
    ml.fit(x,y)
    return ml

def future_prediction(ml,sd):
    fut_days=pd.DataFrame({"Datess":list(range(sd,sd+8))})
    fur_prd=ml.predict(fut_days)
    fut_df=pd.DataFrame(
        {"Fut_Datess":fut_days["Datess"],"Predicted Energy Usage":fur_prd})
    return fut_df

def plot_usage(df):
    plt.figure(figsize=(9,5))
    plt.plot(df["Date"],df["Appliance_Usage_kWh"],label="Daily usage")
    plt.plot(df["Date"],df["Appliance_Usage_kWh"].rolling(window=7).mean(),label="Weekly Usage")
    plt.legend()
    st.pyplot(plt)

st.set_page_config(page_title="🏠Residential Energy Consumption ⚡",
                            layout="centered")
st.title("🏠Residential Energy Consumption    & Forecasting Dashboards⚡") 
df=load_data()
st.header("Add Todays Usage")
with st.form("Entry form "):
    new_date=st.date_input("Date")
    new_usage=st.number_input("Energy usage",min_value=0.0,step=0.1)
    submit=st.form_submit_button("Add the entry")
    if submit:
        new_row=pd.DataFrame(
            {"Date":[pd.to_datetime(new_date)],"Appliance_Usage_kWh":[new_usage],
            "Days":[pd.to_datetime(new_date).day_name()]})
    
        df_up=pd.concat([df,new_row],ignore_index=True)
        df_up.to_csv("residential_energy_usage.csv",index=False)
        st.rerun()

st.header("Energy Usage Trend")
plot_usage(df)

st.header("Next 7 Days Prediction")
ml=train_model(df)
sd=df["Date"].dt.dayofyear.max()
st.dataframe(future_prediction(ml,sd=1))
