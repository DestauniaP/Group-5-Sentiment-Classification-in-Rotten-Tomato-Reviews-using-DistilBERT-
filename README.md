# Group-5-Sentiment-Classification-in-Rotten-Tomato-Reviews-using-DistilBERT-
Sentiment Classification in Rotten Tomato Reviews using DistilBERT 

## Project Overview & Objectives
**Task Definition:** Binary Text Classification that analyzes sentiment distinction (positive or negative)
**Problem Statement:** Using a rule-based ML approach fails to capture contextual nuances in user content that can turn things like movie reviews into useable information that can help organizations with automated sentiment extraction. Social media platforms and digital marketplaces produce a high volume of user-generated content. Public opinion is very useful for companies; however, the rate at which this content is being produce cannot be processed within human capacity. With all the nuances of human language, rule-base ML approaches often fail to capture contextual semantics. This would allow organizations to process thousands of reviews per second, enabling automated brand monitoring.

## Research & Methodology
### Literature Review & Model Selection
* The group decided to use DistilBERT because it is a more practical option that delivers 97% of BERT's language understanding capabilities at 60% faster inference speed. As a model with 40% fewer parameters, taking up less memory makes it suitable for smaller work environments. DistilBERT is already trained to mimic BERT so it is still able to capture complex language nuances.
**Variant 1 ( Paramerter Efficient Baseline):** The core DistilBERT transformer layers and only the classification head.
**Variant 2 (End-to-End Fine-Tuning):** Unfreezes all layers to allow backpropagation through the network.

## Dataset
We used a Rotten Tomatoes Dataset on Hugging Face (https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes), which comprises 10,662 processed user-generated movie reviews.
**Train Set:** 8,530 Samples
**Validation Set:** 1,066 Samples
**Test Set:** 1,066 Samples
**Target Labels:** 0 (Negative), 1 (Positive)

## Environment Setup
Clone the repository and install the following lobraries to ensure full code execution:

```bash
pip install transformers datasets evaluate scikit-learn torch accelerate -r requirements.txt

After installation run all cells, then restart kernel and run cells again to make sure that all libraries have taken affect
