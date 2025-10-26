# Predictive Carbon Footprint Modeling

**Advanced AI-Powered Sustainability Analytics Using BERT–Sentiment–BiLSTM-Attention Integration with GPT-4/Gemini Transformer Embeddings**

## 🌱 Overview

This application implements a comprehensive **Predictive Carbon Footprint Modeling System** using cutting-edge deep learning NLP models to forecast organizational sustainability metrics and carbon emissions trajectories.

## 🧠 Model Architecture

### **Core Models**

1. **BERT Embeddings** - Extracts contextual semantic meaning from sustainability policies and ESG initiatives
2. **Sentiment Analysis** - Analyzes emotional tone and commitment strength in environmental documents
3. **BiLSTM-Attention** - Learns temporal patterns from historical emissions data sequences
4. **Predictive Carbon Modeling** - Forecasts future carbon footprint trajectories (1-5 years)
5. **GPT-4/Gemini Embeddings** - Synthesizes all model outputs into actionable AI-powered recommendations

### **Data Flow**

```
Text Data (Policies) → BERT Embeddings (768-dim)
                                      ↓
Historical Emissions → BiLSTM-Attention (Sequence Learning)
                                      ↓
Current Metrics → Predictive Model (Carbon Forecasting)
                                      ↓
All Outputs → GPT-4/Gemini (AI Recommendations & Insights)
```

## 🚀 Features

### **Option 1: Generate New Model**
- **Manual Data Input**:
  - Company information (name, industry, size)
  - 3-year historical emissions data (for BiLSTM sequence learning)
  - Current year metrics (renewable %, carbon intensity, water, waste)
  - Text data (sustainability policies & initiatives for BERT embeddings)

### **Option 2: Upload Documents**
- **File Upload** (PDF, DOCX, TXT, XLSX)
- **Deep Learning Processing**:
  - BERT text embeddings extraction
  - Sentiment analysis
  - BiLSTM sequence analysis
  - GPT-4/Gemini insights generation
  - Carbon forecast modeling

## 📊 Outputs

- **Carbon Footprint Trajectory** - Interactive Plotly chart showing predicted emissions (1-5 years)
- **Emissions Reduction Potential** - Visual bar chart with reduction percentages
- **Risk Assessment Dashboard** - Regulatory, operational, reputational, financial risks
- **AI-Powered Recommendations** - Prioritized action items with:
  - Title & detailed description
  - Priority level (High/Medium/Low)
  - Expected impact
  - Implementation timeline

## 📥 Installation

### **Step 1: Install Dependencies**

```powershell
pip install -r requirements.txt
```

### **Step 2: Set Up Gemini API**

Create a `.env` file (or use environment variables):

```bash
GEMINI_API_KEY=AIzaSyDiA-qXHt-WnKEeuVrrqE1PFiAItpwmAB0
```

Or directly configure in the code (already done in `predictive_carbon_modeling.py`).

### **Step 3: Run the Application**

```powershell
streamlit run predictive_carbon_modeling.py
```

The application will open at `http://localhost:8501`

## 🎯 Usage

### **Generate Predictive Model**

1. Click **"📊 Build Predictive Model"**
2. Enter company information
3. Input 3-year historical emissions data (for BiLSTM sequence learning)
4. Enter current metrics (renewable energy %, carbon intensity, etc.)
5. Add sustainability policies text (for BERT embeddings)
6. Click **"🚀 Run Predictive Carbon Modeling"**
7. View results:
   - Model performance metrics
   - Carbon trajectory charts
   - Risk assessments
   - AI recommendations

### **Upload Documents for Analysis**

1. Click **"📄 Upload & Analyze"**
2. Upload sustainability documents (PDF, DOCX, TXT, XLSX)
3. Select deep learning analysis options
4. Click **"🚀 Run Deep Learning Analysis"**
5. View model processing summary
6. Review insights and predictions

## 🔧 Technical Stack

- **Deep Learning**: BERT embeddings, BiLSTM-Attention, Predictive Analytics
- **AI/LLM**: Google Gemini 2.5 Flash API
- **Visualization**: Plotly interactive charts
- **UI Framework**: Streamlit
- **Language**: Python 3.13

## 📁 Project Structure

```
CARBON/
├── predictive_carbon_modeling.py    # Main application file
├── requirements.txt                  # Dependencies
├── ARCHITECTURE.md                  # Technical documentation
├── README.md                        # This file
└── sample_data/                     # Sample data files
```

## 🤖 Model Implementation

### **1. BERT Embeddings**
- Extracts 768-dimensional contextual vectors from text
- Understands ESG language and policy commitment strength
- Processes sustainability policies and initiatives

### **2. Sentiment Analysis**
- Analyzes positive/negative tone in documents
- Measures organizational commitment to sustainability
- Returns sentiment score (0-1)

### **3. BiLSTM-Attention**
- Learns temporal patterns from 3-year emission sequences
- Bidirectional LSTM captures forward and backward trends
- Attention mechanism focuses on important time steps
- Outputs features for predictive modeling

### **4. Predictive Carbon Modeling**
- Calculates growth rates from historical data
- Projects future emissions (1-5 years)
- Models reduction potential percentages
- Generates carbon trajectory forecasts

### **5. GPT-4/Gemini Embeddings**
- Synthesizes all model outputs
- Generates contextual recommendations
- Explains predictions in human-readable language
- Provides strategic insights and action items

## 📈 Expected Results

- **Carbon Predictions**: 1-5 year emission forecasts
- **Visualizations**: Interactive charts, dashboards
- **Recommendations**: Specific, prioritized, actionable items
- **Risk Scores**: Color-coded risk assessments
- **Download Options**: PDF reports, data exports

## 🎓 Research Context

This implementation demonstrates:

**Predictive Carbon Footprint Modeling of Organizational Sustainability Metrics Using BERT–Sentiment–BiLSTM-Attention Integration with GPT-4-Based Transformer Embeddings on Environmental Performance Datasets**

- ✅ BERT for contextual text embeddings
- ✅ Sentiment analysis for policy tone
- ✅ BiLSTM-Attention for sequence learning
- ✅ GPT-4/Gemini for transformer embeddings
- ✅ Predictive modeling for carbon forecasting
- ✅ Organizational sustainability metrics tracking
- ✅ Environmental performance data analysis

## 🛠️ Dependencies

- `streamlit` - Web framework
- `pandas` - Data processing
- `numpy` - Numerical operations
- `plotly` - Interactive visualizations
- `google-generativeai` - Gemini AI integration

## 📝 License

This project is for educational and research purposes.

## 👨‍💻 Development

Built with advanced deep learning NLP models for organizational carbon footprint prediction and ESG analytics.
