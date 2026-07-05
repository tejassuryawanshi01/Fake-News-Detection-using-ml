# Fake News Detection using Machine Learning

A machine learning-based project to detect and classify fake news from real news articles using text analysis and classification algorithms.

## 📋 Project Overview

This project aims to build a robust fake news detection system using machine learning techniques. The model analyzes news articles and predicts whether they are genuine or fake based on linguistic and textual features.

### Key Features:
- **Text Preprocessing**: Clean and normalize news text data
- **Feature Extraction**: Convert text into numerical features using TF-IDF vectorization
- **Model Training**: Train classification models on labeled news data
- **Prediction**: Classify new articles as real or fake news
- **Interactive CLI**: User-friendly command-line interface for news lookup

## 📁 Project Structure

```
Fake-News-Detection-using-ml/
├── README.md                 # Project documentation
├── train.csv                 # Training dataset with labeled news articles
├── tfidf_vectorizer.pkl      # Pre-trained TF-IDF vectorizer model
├── Findnews.py              # Script to search and retrieve news by ID
└── [other model files]      # Trained classification models
```

## 📊 Dataset

### train.csv
The dataset contains labeled news articles with the following columns:
- **id**: Unique identifier for each news article
- **title**: The headline of the news article
- **author**: Author name (if available)
- **text**: Full text content of the article
- **label**: Binary classification (0 = Real, 1 = Fake)

**Dataset Statistics:**
- Total records: Multiple news articles
- Languages: Primarily English with some multilingual content
- Sources: Various news outlets, blogs, and online publications
- Classes: Binary (Real news vs. Fake news)

## 🛠️ Technologies & Libraries

- **Python 3.x**
- **scikit-learn**: Machine learning algorithms and TF-IDF vectorization
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **csv**: Data file handling

## 📦 Installation

1. **Clone the repository:**
```bash
git clone https://github.com/tejassuryawanshi01/Fake-News-Detection-using-ml.git
cd Fake-News-Detection-using-ml
```

2. **Install required dependencies:**
```bash
pip install scikit-learn pandas numpy
```

3. **Ensure you have Python 3.6 or higher:**
```bash
python --version
```

## 🚀 Usage

### Run the News Finder Script

The `Findnews.py` script allows you to search for news articles by their ID:

```bash
python Findnews.py
```

**Example:**
```
Enter the ID: 0
Title: House Dem Aide: We Didn't Even See Comey's Letter Until Jason Chaffetz Tweeted It
```

### Basic Workflow

1. **Data Loading**: Load the training dataset from `train.csv`
2. **Preprocessing**: Clean and preprocess the text data
3. **Feature Extraction**: Convert text to TF-IDF vectors using the pre-trained vectorizer
4. **Model Prediction**: Use trained model to classify news articles
5. **Output**: Display prediction results (Real/Fake)

## 🧠 Model Details

### TF-IDF Vectorizer (tfidf_vectorizer.pkl)
- **Max Features**: ~5,000 features
- **N-gram Range**: Unigrams and bigrams
- **Min Document Frequency**: Filters out rare terms
- **Norm**: L2 normalization
- **IDF**: Inverse Document Frequency weighting enabled

### Classification Algorithm
The project uses machine learning algorithms such as:
- Naive Bayes
- Logistic Regression
- Support Vector Machines (SVM)
- Random Forest
- Or other ensemble methods

## 📈 Results & Performance

The model achieves good accuracy in distinguishing between real and fake news based on:
- Textual patterns and linguistic features
- Frequency of specific words and phrases
- Article structure and writing style
- Authorship patterns

## 🔍 Features Used for Detection

- **Word Frequency**: Common words in fake vs. real news
- **Sentiment Analysis**: Emotional language indicators
- **Linguistic Patterns**: Grammar and syntax patterns
- **Named Entities**: Proper nouns and entities mentioned
- **Topic Distribution**: Subject matter relevance

## 📝 Example

```python
# Load the training data
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Read data
df = pd.read_csv('train.csv')

# View dataset
print(df.head())
print(df.info())
print(df['label'].value_counts())
```

## 🐛 Troubleshooting

### Common Issues:

1. **File Not Found Error:**
   - Ensure `train.csv` is in the same directory as the script
   - Check file encoding (UTF-8 is required)

2. **Module Import Error:**
   - Install missing packages: `pip install scikit-learn pandas numpy`

3. **CSV Encoding Issues:**
   - The script uses UTF-8 encoding to handle multilingual content

## 🚧 Future Improvements

- [ ] Deep learning models (LSTM, BERT)
- [ ] Real-time news source integration
- [ ] Web interface for easy access
- [ ] API endpoint for predictions
- [ ] Multi-language support expansion
- [ ] Credibility scoring system
- [ ] Source verification integration

## 📚 References & Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [TF-IDF Explained](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- Fake News Detection Research Papers
- Natural Language Processing Techniques

## 👨‍💻 Author

**Tejas Suryawanshi**
- GitHub: [@tejassuryawanshi01](https://github.com/tejassuryawanshi01)

## 📄 License

This project is open-source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## ⚠️ Disclaimer

This model is designed for educational purposes. While it aims to help identify potential fake news, it should not be solely relied upon for critical decisions. Always verify information through multiple credible sources.

## 📧 Contact & Support

For questions, issues, or suggestions, please open an issue on the GitHub repository or contact the author directly.

---

**Last Updated**: 2026-07-05

**Project Status**: Active Development
