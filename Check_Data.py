import pandas as pd

#  CHECK DATASET 1

## Read Dataset1 and Dataset2
d1 = pd.read_csv ("/content/drive/MyDrive/HIT140/dataset1.csv")
d2 = pd.read_csv ("/content/drive/MyDrive/HIT140/dataset2.csv")

## Show Data
print("dataset 1 -> row x column:", d1.shape)
print("dataset 2 -> row x column:", d2.shape)

## Show column name
print("\nColumn Dataset 1:", list(d1.columns))
print("Column Dataset 2:", list(d2.columns))

## Show data types
print(d1.dtypes)
print(d2.dtypes)

## Change Datatype to datetime
d1["start_time"] = pd.to_datetime(d1["start_time"], dayfirst=True)
d1["rat_period_start"] = pd.to_datetime(d1["rat_period_start"], dayfirst=True)
d1["rat_period_end"] = pd.to_datetime(d1["rat_period_end"], dayfirst=True)
d1["sunset_time"] = pd.to_datetime(d1["sunset_time"], dayfirst=True)
d2["time"] = pd.to_datetime(d2["time"], dayfirst=True)

## Recheck data types
print(d1.dtypes)
print(d2.dtypes)

## Check weird value ("start_time") (OK)
print(d1["start_time"].unique())

## Check weird value ("bat_landing_to_food") (Not OK)
weird_values = d1[d1["bat_landing_to_food"] % 1 !=0]
print(weird_values[["bat_landing_to_food"]])

## Check weird value ("rat_period_start") (OK)
print(d1["rat_period_start"].unique())

## Check weird value ("rat_period_end") (OK)
print(d1["rat_period_end"].unique())

## Check weird value ("seconds_after_rat_arrival") (OK)
negatif =  d1[d1["seconds_after_rat_arrival"] < 0]
print ("Total Negatif Value :", len(negatif))
print ("Total NO Value:", d1["seconds_after_rat_arrival"].isna().sum())
print ("Minimum Value:", d1["seconds_after_rat_arrival"].min())
print ("Maximum Value:", d1["seconds_after_rat_arrival"].max())

## Check weird value ("risk") (OK)
print("unique value:", d1["risk"].unique())

## Check weird value ("reward") (OK)
print("unique value:", d1["reward"].unique())

## Check weird value ("month") (OK)
print("unique value:", d1["month"].unique())

## Check weird value ("hours_after_sunset") (OK)
print(d1["hours_after_sunset"].describe())
print("No Value:", d1["hours_after_sunset"].isna().sum())

## Check weird value ("season") (OK)
print("unique value:", d1["season"].unique())

# CHECK DATASET 2

## Check weird value ("start_time") (OK)
print(d2["time"].unique())

## check weird value ("month") (OK)
print(d2["month"].unique())

## check weird value ("hours_after_sunset")
print(d2["hours_after_sunset"].describe())
print("No Value:", d2["hours_after_sunset"].isna().sum())

## Check weird value ("bat_landing_number") (OK)
weird_values = d2[d2["bat_landing_number"] % 1 !=0]
print(weird_values[["bat_landing_number"]])

## Check weird value ("food_availability") (OK)
weird_values = d2[d2["food_availability"] < 0]
print(weird_values[["food_availability"]])

## Check weird value ("rat_minutes") (OK)
weird_values = d2[d2["rat_minutes"] < 0]
print(weird_values[["rat_minutes"]])

## Check weird value ("rat_arrival_number") (OK banget)

print(d2["rat_arrival_number"].unique())
