import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

def main():
    df = pd.DataFrame({'x':[1,2,3,4], 'y':[1.5, 3.5, 5.5, 7.5]})
    X = df[['x']]
    y = df['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    print("Score:", model.score(X_test, y_test))

if __name__ == '__main__':
    main()
