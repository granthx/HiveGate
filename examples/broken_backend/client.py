import yaml


def fetch_profile(url):
    import requests

    resp = requests.get(
        url,
        headers={"Accept": "application/json"},
    )
    return resp.json()


def load_settings(text):
    return yaml.load(text)
