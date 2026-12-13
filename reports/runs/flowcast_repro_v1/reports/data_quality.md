# FlowCast Data Quality Report

## Dataset Information

- Traffic records: 176701
- Weather records: 10872
- Calendar records: 151
- Traffic roads: 25
- Rejected traffic records: 2471

## Missing Values

### Traffic Data

road_id               0
road_name             0
latitude              0
longitude             0
weather_station_id    0
date                  0
time                  0
traffic_volume        0
vehicle_count         0
vehicle_type_dist     0
avg_speed             0
occupancy             0
congestion_level      0
travel_time           0
accident_count        0
signal_timing         0
road_capacity         0
timestamp             0

### Weather Data

station_id           0
date                 0
time                 0
weather_condition    0
temperature          0
rainfall             0
visibility           0
timestamp            0

## IQR Outlier Analysis

| Column | Lower Limit | Upper Limit | Outliers |
|---|---:|---:|---:|
| traffic_volume | -414.00 | 1210.00 | 2079 |
| vehicle_count | -414.00 | 1210.00 | 2146 |
| avg_speed | 14.15 | 72.95 | 4705 |
| occupancy | -30.05 | 87.95 | 999 |
| travel_time | -0.63 | 6.92 | 10996 |

Valid high traffic observations were retained.

## JSON Validation

- Invalid vehicle type JSON records: 0

## Weather Category Harmonisation

weather_condition
clear       8168
cloudy      1844
rain         426
overcast     358
fog           76

## Congestion Distribution

congestion_level
Free-flow    108544
Moderate      42098
Heavy         16311
Severe         9748

## Cleaning Summary

- Duplicate traffic records removed.
- Invalid numeric values converted to missing values.
- Missing traffic and weather values imputed.
- Congestion labels derived using the PRD V/C thresholds.
- Weather labels harmonised.
- Vehicle type JSON records validated.
- Raw datasets preserved unchanged.