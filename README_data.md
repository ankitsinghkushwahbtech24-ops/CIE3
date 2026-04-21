# Dataset Information

## Full Dataset

The full dataset used in this project is publicly available on Kaggle:

🔗 **[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)**

### Files Required
| File | Records | Label |
|------|---------|-------|
| `True.csv` | 21,417 | Real News (1) |
| `Fake.csv` | 23,481 | Fake News (0) |
| **Total** | **44,898** | |

### Download Instructions
1. Create a free Kaggle account at [kaggle.com](https://www.kaggle.com)
2. Download `True.csv` and `Fake.csv`
3. Place both files in this `/data` directory

---

## Sample Data (Provided)

`sample_data.csv` — contains **50 dummy rows** (25 real, 25 fake) for testing the pipeline without the full dataset.

### Columns
| Column | Description |
|--------|-------------|
| `title` | News article headline |
| `text` | Full article body text |
| `label` | 1 = Real News, 0 = Fake News |

---

## Data Preprocessing Steps

1. Merge `True.csv` (label=1) and `Fake.csv` (label=0)
2. Remove non-alphabetic characters
3. Convert to lowercase
4. Remove stopwords (NLTK)
5. Tokenize with vocabulary size of 10,000
6. Pad sequences to length 200

---

> **Note:** Due to file size constraints, only sample data is included in this repository. The full dataset must be downloaded separately from Kaggle.
