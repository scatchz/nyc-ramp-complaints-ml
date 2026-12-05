import re
import pickle
import warnings
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

FOLDER = Path(__file__).parent
RAW_PATH = FOLDER / 'data' / 'Pedestrian_Ramp_Complaints_20261204.csv'
DATA_PATH = FOLDER / 'data' / 'clean_ramp_complaints.csv'
MODEL_PATH = FOLDER / 'model.pkl'
RANDOM_STATE = 42

CATEGORICAL = ['Borough', 'Community_District', 'source', 'BulkComplaint']
NUMERIC = ['year', 'month', 'day_of_week', 'Block', 'complaint_size', 'corner_prev_complaints',
           'has_avenue', 'has_street', 'has_broadway', 'wide_road', 'small_road', 'condo_lot']
FEATURES = CATEGORICAL + NUMERIC
LOCATION = ['Borough', 'Community_District', 'Block']

STREET_PATTERNS = {'has_avenue': 'AVENUE',
                   'has_street': 'STREET',
                   'has_broadway': 'BROADWAY',
                   'wide_road': 'BOULEVARD|PARKWAY|EXPRESSWAY|TURNPIKE|HIGHWAY',
                   'small_road': 'COURT|TERRACE|DRIVE|LANE|PLACE|DEAD END'}

SOURCE_NAMES = {'311': '311 (member of the public)',
                'DOT': 'DOT reference number',
                'DOT internal': 'DOT internal',
                'Bulk complaint': 'Bulk complaint',
                'Other': 'Other'}

NOTEBOOK_RESULTS = pd.DataFrame({
    'Accuracy': [0.499, 0.669, 0.690, 0.685, 0.687],
    'Precision': [0.000, 0.661, 0.676, 0.671, 0.673],
    'Recall': [0.000, 0.698, 0.734, 0.729, 0.731],
    'F1': [0.000, 0.679, 0.704, 0.699, 0.701],
    'ROC-AUC': [0.500, 0.716, 0.721, 0.755, 0.752],
}, index=['Baseline', 'Logistic Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting'])



@st.cache_data
def load_raw():
    return pd.read_csv(RAW_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, dtype={'Borough': str, 'Community_District': str, 'source': str,
                                         'BulkComplaint': str, 'complaint_key': str})


@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


@st.cache_data
def get_splits():
    data = load_data()
    X, y, groups = data[FEATURES], data['target'], data['complaint_key']
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, y_train, groups_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]

    fit_idx, val_idx = next(splitter.split(X_train, y_train, groups_train))

    return {'X_test': X.iloc[test_idx], 'y_test': y.iloc[test_idx],
            'X_fit': X_train.iloc[fit_idx], 'y_fit': y_train.iloc[fit_idx],
            'X_val': X_train.iloc[val_idx], 'y_val': y_train.iloc[val_idx]}


def build_pipeline(estimator, scaling, use_location):
    categorical = [c for c in CATEGORICAL if use_location or c not in LOCATION]
    numeric = [c for c in NUMERIC if use_location or c not in LOCATION]

    numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scaling == 'StandardScaler':
        numeric_steps.append(('scaler', StandardScaler()))
    elif scaling == 'MinMaxScaler':
        numeric_steps.append(('scaler', MinMaxScaler()))

    preprocessor = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), categorical),
                                      ('num', Pipeline(numeric_steps), numeric)])
    return Pipeline([('prep', preprocessor), ('model', estimator)])


def scores(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {'Accuracy': accuracy_score(y_true, pred),
            'Precision': precision_score(y_true, pred, zero_division=0),
            'Recall': recall_score(y_true, pred, zero_division=0),
            'F1': f1_score(y_true, pred, zero_division=0),
            'ROC-AUC': roc_auc_score(y_true, prob)}


def confusion_table(y_true, pred):
    matrix = confusion_matrix(y_true, pred, labels=[0, 1])
    return pd.DataFrame(matrix, index=['Actual: No', 'Actual: Yes'], columns=['Predicted: No', 'Predicted: Yes'])


def make_features(borough, district, source, bulk, complaint_date, block, lot,
                  corners, previous, street1, street2):
    row = {'Borough': borough,
           'Community_District': district,
           'source': source,
           'BulkComplaint': bulk,
           'year': complaint_date.year,
           'month': complaint_date.month,
           'day_of_week': complaint_date.weekday(),
           'Block': block,
           'complaint_size': corners,
           'corner_prev_complaints': previous}
    streets = f'{street1} | {street2}'.upper()
    for name, pattern in STREET_PATTERNS.items():
        row[name] = int(re.search(pattern, streets) is not None)
    row['condo_lot'] = int(lot >= 7501)
    return pd.DataFrame([row])



def data_page():
    st.title('Data exploration')
    st.write('Complaints about broken pedestrian ramps in New York City (NYC DOT, NYC Open Data). '
             'The target is whether a temporary repair was feasible.')
    data = load_data()

    borough = st.selectbox('Borough', ['All boroughs'] + sorted(data['Borough'].unique()))
    view = data if borough == 'All boroughs' else data[data['Borough'] == borough]

    col1, col2, col3 = st.columns(3)
    col1.metric('Complaints', f'{len(view):,}')
    col2.metric('Temporary repair feasible', f'{view["target"].mean():.0%}')
    col3.metric('Years', f'{view["year"].min()} - {view["year"].max()}')

    per_year = view.groupby('year')['target'].agg(['size', 'mean']).reset_index()
    per_year.columns = ['Year', 'Complaints', 'Share feasible']
    per_year['Year'] = per_year['Year'].astype(str)

    st.subheader('Complaints per year')
    st.bar_chart(per_year, x='Year', y='Complaints', sort=False)

    st.subheader('Share of complaints where a temporary repair was feasible')
    st.line_chart(per_year, x='Year', y='Share feasible')

    st.subheader('Share feasible by how the complaint came in')
    by_source = view.groupby('source')['target'].mean().sort_values(ascending=False).reset_index()
    by_source.columns = ['Source', 'Share feasible']
    by_source['Source'] = by_source['Source'].map(SOURCE_NAMES)
    st.bar_chart(by_source, x='Source', y='Share feasible', horizontal=True, sort=False)

    st.subheader('Share feasible by number of corners in the complaint')
    corner_groups = pd.cut(view['complaint_size'], [0, 1, 2, 5, 20, 40], labels=['1', '2', '3-5', '6-20', '21+'])
    by_corners = view.groupby(corner_groups, observed=True)['target'].mean().reset_index()
    by_corners.columns = ['Corners in the complaint', 'Share feasible']
    by_corners['Corners in the complaint'] = by_corners['Corners in the complaint'].astype(str)
    st.bar_chart(by_corners, x='Corners in the complaint', y='Share feasible', sort=False)

    st.subheader('Share feasible by borough (all of NYC)')
    by_borough = data.groupby('Borough')['target'].mean().sort_values(ascending=False).reset_index()
    by_borough.columns = ['Borough', 'Share feasible']
    st.bar_chart(by_borough, x='Borough', y='Share feasible', horizontal=True, sort=False)

    st.subheader('The data')
    st.dataframe(view)



def preprocessing_page():
    st.title('Preprocessing')
    st.write('How the raw file was cleaned and turned into features. The numbers are calculated from the files.')
    raw = load_raw()
    data = load_data()

    no_outcome = raw['Temp_Repair_Feasible'].isna()
    kept = raw[~no_outcome]
    duplicates = kept.duplicated().sum()
    kept = kept.drop_duplicates()
    block_zero = (kept['Block'] == 0).sum()
    contradicting = ((kept['Temp_Repair_Feasible'] == 'No') & kept['Temp_Repair_Date'].notna()).sum()
    pending = (kept['Temp_Repair_Feasible'] == 'Pending Determination').sum()

    st.subheader('Cleaning steps')
    steps = pd.DataFrame({
        'Step': ['Rows in the raw file',
                 'No outcome and no date (removed)',
                 'Exact duplicate rows (removed)',
                 'Block = 0, not a real tax block (set to missing, filled with the median)',
                 'Marked "No" but with a repair date (removed)',
                 '"Pending Determination", no final answer yet (kept aside)',
                 'Rows used for modelling'],
        'Rows': [len(raw), no_outcome.sum(), duplicates, block_zero, contradicting, pending, len(data)]})
    st.table(steps.set_index('Step'))

    st.subheader('Removed columns (leakage)')
    st.markdown('`Temp_Repair_Date`, `Temp_Repair_Type`, `Second_Temp_Repair_Needed` and `Date_Second_Temp_Repair` '
                'are only filled in after DOT has decided, so they cannot be used to predict the decision.')

    st.subheader('Missing values')
    st.markdown(f'- **Complaint_Date and Temp_Repair_Feasible**: missing in the same {no_outcome.sum()} rows, '
                'which were removed.\n'
                '- **BulkComplaint**: missing mostly for 2019 complaints, kept as its own category "Unknown".\n'
                '- **Block**: the one invalid value is filled with the median.')

    st.subheader('New features')
    st.markdown('- **source**: who reported the problem, taken from the format of Complaint_ID\n'
                '- **complaint_size**: corners listed in the same complaint (capped at 40)\n'
                '- **corner_prev_complaints**: earlier complaints at the same corner\n'
                '- **year, month, day_of_week**: from the complaint date\n'
                '- **street flags**: avenue, street, Broadway, wide road or small road at the corner\n'
                '- **condo_lot**: the lot next to the corner is a condominium lot')

    st.subheader('Encoding and scaling')
    st.markdown('- Categorical features: **one-hot encoding**\n'
                '- Numeric features: **median imputation**, then **StandardScaler**\n'
                '- Both are inside the model pipeline, so they are fitted on the training data only. '
                'Other choices can be tried on the Model training page.')

    st.subheader('Training, validation and test sets')
    splits = get_splits()
    sizes = pd.DataFrame({
        'Set': ['Training', 'Validation', 'Test'],
        'Rows': [len(splits['y_fit']), len(splits['y_val']), len(splits['y_test'])],
        'Share of Yes': [f'{splits[s].mean():.1%}' for s in ['y_fit', 'y_val', 'y_test']]})
    st.table(sizes.set_index('Set'))
    st.caption('The split is done by complaint, so corners from the same complaint are never in two sets.')

    st.subheader('Cleaned data')
    st.dataframe(data.head(20))



def training_page():
    st.title('Model training')
    st.write('Train a model with your own settings. It is trained on the training set and checked on the '
             'validation set. The test set is kept for the Evaluation page.')
    splits = get_splits()

    algorithm = st.selectbox('Algorithm', ['Logistic Regression', 'Decision Tree', 'Random Forest',
                                           'Gradient Boosting'], index=2)

    st.subheader('Preprocessing choices')
    scaling = st.radio('Scaling of numeric features', ['StandardScaler', 'MinMaxScaler', 'No scaling'],
                       horizontal=True)
    use_location = st.checkbox('Use location features (borough, community district, block)', value=True)

    st.subheader('Hyperparameters')
    st.caption('The default values are the best ones found with GridSearchCV in the notebook.')
    if algorithm == 'Logistic Regression':
        c_value = st.select_slider('C (smaller = stronger regularisation)',
                                   options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=0.1)
        model = LogisticRegression(C=c_value, max_iter=2000)
    elif algorithm == 'Decision Tree':
        max_depth = st.slider('max_depth', 1, 30, 5)
        min_leaf = st.slider('min_samples_leaf', 1, 50, 1)
        model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, criterion='entropy',
                                       random_state=RANDOM_STATE)
    elif algorithm == 'Random Forest':
        n_trees = st.slider('n_estimators (number of trees)', 50, 500, 300, step=50)
        max_depth = st.slider('max_depth', 2, 30, 10)
        min_leaf = st.slider('min_samples_leaf', 1, 50, 10)
        model = RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth, min_samples_leaf=min_leaf,
                                       max_features=0.3, random_state=RANDOM_STATE)
    else:
        n_trees = st.slider('n_estimators (number of trees)', 50, 500, 100, step=50)
        learning_rate = st.select_slider('learning_rate', options=[0.01, 0.05, 0.1, 0.2, 0.5], value=0.05)
        max_depth = st.slider('max_depth', 1, 8, 3)
        model = GradientBoostingClassifier(n_estimators=n_trees, learning_rate=learning_rate,
                                           max_depth=max_depth, random_state=RANDOM_STATE)

    if st.button('Train model', type='primary'):
        with st.spinner('Training...'):
            pipeline = build_pipeline(model, scaling, use_location)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                pipeline.fit(splits['X_fit'], splits['y_fit'])
            train_scores = scores(splits['y_fit'], pipeline.predict_proba(splits['X_fit'])[:, 1])
            val_prob = pipeline.predict_proba(splits['X_val'])[:, 1]
            val_scores = scores(splits['y_val'], val_prob)

        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            st.warning('The model did not fully converge. This happens with logistic regression without '
                       'scaling, because some features (like Block) have very large values.')

        st.subheader('Results')
        st.dataframe(pd.DataFrame([train_scores, val_scores], index=['Training set', 'Validation set']).round(3))

        gap = train_scores['ROC-AUC'] - val_scores['ROC-AUC']
        if gap > 0.15:
            st.warning(f'The training ROC-AUC is {gap:.2f} higher than the validation ROC-AUC. '
                       'The model is probably overfitting.')
        else:
            st.info(f'Difference between training and validation ROC-AUC: {gap:.2f}.')

        st.subheader('Confusion matrix (validation set)')
        st.table(confusion_table(splits['y_val'], (val_prob >= 0.5).astype(int)))
        st.caption('This model is not saved. The Evaluation and Prediction pages use the final model '
                   'from the notebook (model.pkl).')



def evaluation_page():
    st.title('Evaluation')
    model = load_model()
    splits = get_splits()
    X_test, y_test = splits['X_test'], splits['y_test']
    prob = model.predict_proba(X_test)[:, 1]

    st.write(f'Final model from the notebook: **{type(model.named_steps["model"]).__name__}**. '
             f'All results use the test set ({len(y_test):,} complaints), which was not used for training or tuning.')

    threshold = st.slider('Decision threshold (predict Yes when the probability is at least this value)',
                          0.10, 0.90, 0.50, step=0.05)
    pred = (prob >= threshold).astype(int)

    columns = st.columns(5)
    for column, (name, value) in zip(columns, scores(y_test, prob, threshold).items()):
        column.metric(name, f'{value:.3f}')
    st.caption('ROC-AUC does not depend on the threshold.')

    st.subheader('Confusion matrix')
    st.table(confusion_table(y_test, pred))

    st.subheader('ROC curve')
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc = pd.DataFrame({'False positive rate': fpr, 'True positive rate': tpr})
    st.line_chart(roc, x='False positive rate', y='True positive rate')

    st.subheader('All models from the notebook (test set, threshold 0.5)')
    st.dataframe(NOTEBOOK_RESULTS)

    st.subheader('Most important features')
    names = [name.split('__', 1)[1] for name in model.named_steps['prep'].get_feature_names_out()]
    estimator = model.named_steps['model']
    values = estimator.feature_importances_ if hasattr(estimator, 'feature_importances_') else abs(estimator.coef_[0])
    importance = pd.Series(values, index=names).sort_values(ascending=False).head(10).reset_index()
    importance.columns = ['Feature', 'Importance']
    st.bar_chart(importance, x='Feature', y='Importance', horizontal=True, sort=False)



def prediction_page():
    st.title('Prediction')
    st.write('Enter the details of a new complaint. The model estimates if a temporary repair will be feasible.')
    data = load_data()
    model = load_model()

    col1, col2 = st.columns(2)
    with col1:
        borough = st.selectbox('Borough', sorted(data['Borough'].unique()))
        districts = sorted(data.loc[data['Borough'] == borough, 'Community_District'].unique(), key=int)
        district = st.selectbox('Community district', districts)
        street1 = st.text_input('First street', placeholder='e.g. BROADWAY')
        street2 = st.text_input('Second street', placeholder='e.g. WEST 72 STREET')
        default_block = int(data.loc[data['Borough'] == borough, 'Block'].median())
        block = st.number_input('Tax block', min_value=1, max_value=20000, value=default_block, step=1)
        lot = st.number_input('Tax lot', min_value=1, max_value=9999, value=1, step=1)
    with col2:
        complaint_date = st.date_input('Complaint date', value=date.today(), min_value=date(2018, 1, 1),
                                       max_value=date.today())
        sources = [s for s in SOURCE_NAMES if s in set(data['source'])]
        source = st.selectbox('How the complaint came in', sources, format_func=lambda s: SOURCE_NAMES[s])
        bulk = st.selectbox('Bulk complaint?', ['No', 'Yes', 'Unknown'])
        corners = st.number_input('Corners listed in the same complaint', min_value=1, max_value=40, value=1, step=1)
        previous = st.number_input('Earlier complaints at this corner', min_value=0, max_value=20, value=0, step=1)

    if st.button('Predict', type='primary'):
        new_complaint = make_features(borough, district, source, bulk, complaint_date, block, lot,
                                      corners, previous, street1, street2)
        new_complaint = new_complaint[model.feature_names_in_]
        prob = model.predict_proba(new_complaint)[0, 1]

        st.metric('Probability that a temporary repair is feasible', f'{prob:.0%}')
        if prob >= 0.5:
            st.success('Prediction: a temporary repair is likely to be FEASIBLE.')
        else:
            st.warning('Prediction: a temporary repair is likely NOT feasible.')
        st.caption('This is an estimate based on past complaints. An inspector still has to check the corner.')



missing = [p.relative_to(FOLDER).as_posix() for p in [RAW_PATH, DATA_PATH, MODEL_PATH] if not p.exists()]
if missing:
    st.error('Missing files: ' + ', '.join(missing) + '. Put the raw CSV in the data folder and run the '
             'notebook first, it creates model.pkl and data/clean_ramp_complaints.csv.')
    st.stop()
if 'complaint_key' not in pd.read_csv(DATA_PATH, nrows=0).columns:
    st.error('data/clean_ramp_complaints.csv was made by an older version of the notebook. '
             'Run the latest notebook again to update it.')
    st.stop()

pages = [st.Page(data_page, title='Data exploration'),
         st.Page(preprocessing_page, title='Preprocessing'),
         st.Page(training_page, title='Model training'),
         st.Page(evaluation_page, title='Evaluation'),
         st.Page(prediction_page, title='Prediction')]
st.navigation(pages).run()