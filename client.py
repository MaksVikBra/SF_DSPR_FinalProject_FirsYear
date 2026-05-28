import requests

BASE_URL = "http://127.0.0.1:5000"


def get_model_features():
    response = requests.get(f"{BASE_URL}/features")
    response.raise_for_status()
    return response.json()


def input_numeric_feature(feature_name):
    value = input(f"{feature_name}: ").strip()
    return float(value)


def input_binary_feature(feature_name):
    while True:
        value = input(f"{feature_name} [0/1]: ").strip()

        if value in ["0", "1"]:
            return int(value)

        print("Введите 0 или 1.")


def input_categorical_feature(feature_name):
    value = input(f"{feature_name}: ").strip()
    return value


def collect_input_data(features_info):
    features = features_info["features"]
    num_cols = features_info["num_cols"]
    cat_cols = features_info["cat_cols"]
    binary_cols = features_info["binary_cols"]

    payload = {}

    print("\nВведите значения числовых признаков:")
    for col in features:
        if col in num_cols:
            payload[col] = input_numeric_feature(col)

    print("\nВведите значения категориальных признаков:")
    for col in features:
        if col in cat_cols:
            payload[col] = input_categorical_feature(col)

    print("\nВведите значения бинарных признаков:")
    for col in features:
        if col in binary_cols:
            payload[col] = input_binary_feature(col)

    return payload


def predict_price(payload):
    response = requests.post(f"{BASE_URL}/predict", json=payload)
    return response


def main():
    features_info = get_model_features()

    payload = collect_input_data(features_info)

    response = predict_price(payload)

    print("\n" + "=" * 60)

    if response.status_code == 200:
        result = response.json()
        print(f"Предсказанная стоимость недвижимости: ${result['predicted_price']:,.2f}")
    else:
        print("Ошибка при предсказании:")
        print(response.json())

    print("=" * 60)


if __name__ == "__main__":
    main()