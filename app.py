from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import io, json, warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ── Train model on the Pima Indians Diabetes dataset ─────────────────────────
PIMA_DATA = """Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
6,148,72,35,0,33.6,0.627,50,1
1,85,66,29,0,26.6,0.351,31,0
8,183,64,0,0,23.3,0.672,32,1
1,89,66,23,94,28.1,0.167,21,0
0,137,40,35,168,43.1,2.288,33,1
5,116,74,0,0,25.6,0.201,30,0
3,78,50,32,88,31.0,0.248,26,1
10,115,0,0,0,35.3,0.134,29,0
2,197,70,45,543,30.5,0.158,53,1
8,125,96,0,0,0.0,0.232,54,1
4,110,92,0,0,37.6,0.191,30,0
10,168,74,0,0,38.0,0.537,34,1
10,139,80,0,0,27.1,1.441,57,0
1,189,60,23,846,30.1,0.398,59,1
5,166,72,19,175,25.8,0.587,51,1
7,100,0,0,0,30.0,0.484,32,1
0,118,84,47,230,45.8,0.551,31,1
7,107,74,0,0,29.6,0.254,31,1
1,103,30,38,83,43.3,0.183,33,0
1,115,70,30,96,34.6,0.529,32,1
3,126,88,41,235,39.3,0.704,27,0
8,99,84,0,0,35.4,0.388,50,0
7,196,90,0,0,39.8,0.451,41,1
9,119,80,35,0,29.0,0.263,29,1
11,143,94,33,146,36.6,0.254,51,1
10,125,70,26,115,31.1,0.205,41,1
7,147,76,0,0,39.4,0.257,43,1
1,97,66,15,140,23.2,0.487,22,0
13,145,82,19,110,22.2,0.245,57,0
5,117,92,0,0,34.1,0.337,38,0
5,109,75,26,0,36.0,0.546,60,0
3,158,76,36,245,31.6,0.851,28,1
3,88,58,11,54,24.8,0.267,22,0
6,92,92,0,0,19.9,0.188,28,0
10,122,78,31,0,27.6,0.512,45,0
4,103,60,33,192,24.0,0.966,33,0
11,138,76,0,0,33.2,0.420,35,0
9,102,76,37,0,32.9,0.665,46,1
2,90,68,42,0,38.2,0.503,27,1
4,111,72,47,207,37.1,1.390,56,1
3,180,64,25,70,34.0,0.271,26,0
7,133,84,0,0,40.2,0.696,37,0
7,106,92,18,0,22.7,0.235,48,0
9,171,110,24,240,45.4,0.721,54,1
7,159,64,0,0,27.4,0.294,40,0
0,180,66,39,0,42.0,1.893,25,1
1,146,56,0,0,29.7,0.564,29,0
2,71,70,27,0,28.0,0.586,22,0
7,103,66,32,0,39.1,0.344,31,1
7,105,0,0,0,0.0,0.305,24,0
2,122,70,27,0,36.8,0.340,27,0
5,158,84,41,210,39.4,0.395,29,1
4,139,80,27,0,18.6,0.241,22,0
3,111,56,39,0,30.1,0.557,30,0
3,132,80,0,0,34.4,0.402,44,1
4,154,62,31,284,32.8,0.237,23,0
3,77,68,27,0,38.2,0.148,41,0
2,128,64,42,0,40.0,1.101,24,0
0,128,68,19,180,30.5,0.999,25,1
1,125,50,40,167,33.3,0.962,28,1
2,130,60,0,0,23.1,0.288,35,0
5,161,52,35,0,24.0,0.340,25,1
9,115,70,0,0,34.6,0.263,38,1
6,132,74,31,0,34.9,0.241,47,1
1,100,74,12,46,19.5,0.149,28,0
1,87,68,34,77,37.6,0.401,24,0
3,174,58,22,194,32.9,0.593,36,1
1,131,64,14,415,23.7,0.389,21,0
5,138,56,28,0,29.3,0.415,37,0
2,104,64,37,64,33.6,0.510,22,1
5,106,70,28,0,34.5,0.386,39,0
2,136,75,26,135,26.0,0.647,24,0
6,110,68,0,0,26.2,0.656,60,0
3,115,66,39,140,38.1,0.150,28,0
1,98,72,28,162,31.2,0.361,29,0
1,116,78,29,0,35.1,0.344,23,0
0,179,50,36,159,37.8,0.455,22,1
3,80,82,31,70,34.2,0.494,27,0
0,139,82,0,0,17.1,0.190,26,0
1,107,68,19,0,26.5,0.165,24,0
2,124,68,28,205,32.9,0.875,30,1
6,91,76,35,250,30.0,0.501,47,0
3,96,56,34,115,24.7,0.944,39,0
4,144,58,28,140,29.5,0.287,37,0
1,103,56,38,225,28.5,0.840,22,0
7,150,78,29,126,35.2,0.692,54,1
6,174,74,0,0,29.7,0.899,69,1
2,106,64,35,119,30.5,1.400,34,0
4,132,86,31,0,28.4,0.419,63,0
4,97,60,23,0,28.2,0.443,22,0
4,124,74,0,0,38.6,0.491,47,0
0,97,76,27,0,35.6,0.378,52,1
6,88,72,0,0,27.6,0.547,53,0
2,75,64,24,55,29.7,0.370,33,0
9,130,70,0,0,34.2,0.652,45,1
5,116,68,0,0,31.6,0.317,52,0
6,114,0,0,0,0.0,0.189,26,0
1,65,60,26,130,23.9,0.261,24,0
5,99,54,28,83,34.0,0.499,30,0
0,131,88,0,0,31.6,0.743,32,1"""

FEATURES = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age']

def build_model():
    df = pd.read_csv(io.StringIO(PIMA_DATA))
    # Replace zeros with median for physiological columns
    for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
        df[col] = df[col].replace(0, df[df[col]!=0][col].median())
    X = df[FEATURES]
    y = df['Outcome']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, scaler, round(acc*100, 1)

MODEL, SCALER, MODEL_ACC = build_model()
FEATURE_IMPORTANCE = dict(zip(FEATURES, MODEL.feature_importances_))

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', accuracy=MODEL_ACC)

@app.route('/predict_manual', methods=['POST'])
def predict_manual():
    try:
        data = request.get_json()
        vals = [float(data[f]) for f in FEATURES]
        # Replace zeros with median for physiological columns
        medians = {'Glucose':117,'BloodPressure':72,'SkinThickness':23,'Insulin':30.5,'BMI':32.0}
        for i, f in enumerate(FEATURES):
            if f in medians and vals[i] == 0:
                vals[i] = medians[f]
        X = np.array(vals).reshape(1,-1)
        X_scaled = SCALER.transform(X)
        pred = int(MODEL.predict(X_scaled)[0])
        prob = float(MODEL.predict_proba(X_scaled)[0][1])
        importances = {k: round(v*100,1) for k,v in FEATURE_IMPORTANCE.items()}
        risk_level = 'HIGH' if prob > 0.65 else ('MODERATE' if prob > 0.35 else 'LOW')
        return jsonify({
            'prediction': pred,
            'probability': round(prob*100, 1),
            'risk_level': risk_level,
            'feature_importance': importances
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    try:
        file = request.files['file']
        df = pd.read_csv(file)
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            return jsonify({'error': f'Missing columns: {missing}'}), 400
        df_feat = df[FEATURES].copy()
        for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
            df_feat[col] = df_feat[col].replace(0, df_feat[df_feat[col]!=0][col].median())
        X_scaled = SCALER.transform(df_feat)
        preds = MODEL.predict(X_scaled)
        probs = MODEL.predict_proba(X_scaled)[:,1]
        results = []
        for i in range(len(df)):
            prob = float(probs[i])
            results.append({
                'row': i+1,
                'prediction': int(preds[i]),
                'probability': round(prob*100,1),
                'risk_level': 'HIGH' if prob>0.65 else ('MODERATE' if prob>0.35 else 'LOW'),
                'data': {f: round(float(df_feat.iloc[i][f]),2) for f in FEATURES}
            })
        diabetic = int(sum(preds))
        return jsonify({
            'total': len(df),
            'diabetic': diabetic,
            'non_diabetic': len(df)-diabetic,
            'results': results
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
