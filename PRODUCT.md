# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Python, Flask, scikit-learn, pandas, HTML/CSS, and small amounts of vanilla JavaScript; deployment target documented for Render.

## Users

Steel-plant energy analysts exploring historical energy consumption and checking scenario estimates.

## Product Purpose

Explore historical energy patterns and estimate `Usage_kWh` from timestamp, reactive power, power-factor readings, and load type. Success means analysts can understand the dataset's recorded patterns and submit a clearly labeled exploratory prediction.

## Capabilities and Constraints

- The dataset is the UCI Steel Industry Energy Consumption dataset, repository 851, with 2018 observations.
- Prediction target: `Usage_kWh`.
- `CO2(tCO2)` is excluded as target leakage. Timestamp-derived features and one-hot categorical encoding are documented.
- The production estimate is not a control-system setpoint or an operational recommendation.
- The project includes baseline and PCA evaluation, a Flask dashboard, a saved pipeline, and deployment documentation.

## Evidence on Hand

The project includes the public UCI dataset CSV, generated evaluation metrics, fitted model artifacts, and data-derived charts. No plant-specific validation data or live deployment URL has been provided.

## Product Principles

- Keep observed data and model estimates clearly distinct.
- Make input assumptions and transformations understandable.
- Prefer measured held-out results over performance claims.
- Preserve accessible, responsive, low-friction workflows.
