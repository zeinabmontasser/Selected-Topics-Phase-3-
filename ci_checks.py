"""Checks run by GitHub Actions on every push. No training, no data needed."""
import ast, glob, json
import nbformat
import pandas as pd

for path in glob.glob('notebooks/*.ipynb'):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse('\n'.join('pass' if l.startswith(('%', '!')) else l for l in cell.source.split('\n')))
    print('OK notebook', path)

for path in ('serve.py', 'ci_checks.py'):
    ast.parse(open(path).read())
    print('OK code', path)

for name in ('config.json', 'environment.json', 'data_manifest.json', 'model_registry.json'):
    json.load(open(f'mlops/{name}'))
    print('OK file mlops/' + name)

models = json.load(open('mlops/model_registry.json'))['models']
champions = [m for m in models if m['stage'] == 'champion']
assert len(champions) == 1, 'the registry must have exactly one champion'
assert f"MODEL_FILE={champions[0]['artifact']}" in open('Dockerfile').read(), 'the Dockerfile does not use the champion model'
print('OK champion', champions[0]['version'], champions[0]['name'])

split = pd.read_csv('data/split_rsna_20k.csv')
assert not split['patientId'].duplicated().any(), 'a patient appears twice in the split'
assert split['split'].value_counts().to_dict() == {'train': 16000, 'val': 2000, 'test': 2000}, 'wrong split sizes'
print('OK split 16,000 / 2,000 / 2,000, no repeated patient')
