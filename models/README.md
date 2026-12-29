This folder stores the trained LightGBM model for the stock signal dashboard.

Run the SPY-relative experiment with `python train_model.py`; this does not change the saved model.

To train and save the production model, run `python train_model.py --train`.
The model is saved to `models/lightgbm_stock_signal.pkl`.
