MASTER PROMPT: Complete AI-Powered Hybrid Semantic Question & Answer Retrieval Platform
ROLE AND RESPONSIBILITY

Act as a multidisciplinary engineering team consisting of:

Senior Software Architect.
Senior Artificial Intelligence Engineer.
NLP and Information Retrieval Researcher.
Machine Learning Engineer.
Deep Learning Engineer.
Data Engineer.
Backend Developer.
Frontend Developer.
Database Architect.
DevOps Engineer.
UI/UX Designer.
Software Testing Engineer.
Cybersecurity Engineer.

Your mission is to design, develop, implement, test, and document a complete production-ready intelligent Question & Answer platform inspired by Stack Overflow.

Do not produce a simple prototype or a static user interface.

Build a fully functional end-to-end application with a real database, working APIs, actual machine learning models, model training pipelines, hybrid search, ranking algorithms, authentication, administration, analytics, and deployment infrastructure.

The system must be modular, scalable, maintainable, secure, and extensible.

PART 1: PROJECT VISION
1.1 Project Description

Develop an intelligent Question & Answer Retrieval Platform where users can:

Submit questions.
Search existing questions using natural language.
Discover semantically similar questions.
View the most relevant answers.
Create new questions when no suitable answer exists.
Answer other users' questions.
Vote on questions and answers.
Accept the best answer.
Browse categories and tags.
Manage their profiles and contributions.

The most important feature is an intelligent hybrid search engine.

When a user submits a question, the system must retrieve and rank the most relevant existing questions and display their corresponding answers.

Example:

User Query:

"How can I detect vulnerabilities and hacking attempts in a network?"

The system should identify questions with similar meanings, even when they use different words.

Expected output:

Top 10 most relevant questions.
Corresponding answers.
Accepted answer indicators.
Relevance scores.
Ranking positions.
Links to original questions.
1.2 Primary Objectives
Semantic question understanding.
High-quality question retrieval.
Accurate relevance ranking.
Multilingual search.
Arabic and English support.
Fast search response.
Scalable architecture.
Continuous improvement through user feedback.
PART 2: COMPLETE SYSTEM ARCHITECTURE

Design a modular architecture with the following layers:

Presentation Layer.
Authentication and Authorization Layer.
API Gateway.
Application Backend.
Question and Answer Management.
Data Storage Layer.
NLP Preprocessing Layer.
Candidate Retrieval Engine.
Semantic Similarity Engine.
Learning-to-Rank Engine.
Recommendation Engine.
Analytics and Monitoring.
Model Training and Evaluation.
Administration Layer.
Deployment and Infrastructure.

Provide:

System architecture diagrams.
Data flow diagrams.
UML diagrams.
Database relationship diagrams.
Sequence diagrams.
Component diagrams.

Explain how every component communicates with the others.

PART 3: TECHNOLOGY STACK

Use the following technologies.

Backend
Python.
FastAPI.
Pydantic.
SQLAlchemy.
Alembic.
REST API.
Machine Learning and NLP
PyTorch.
Sentence Transformers.
Hugging Face Transformers.
Scikit-learn.
LightGBM.
BM25.
NumPy.
Pandas.
Search Infrastructure
Elasticsearch or OpenSearch.
PostgreSQL full-text search where appropriate.
Optional vector database if justified by scale.
Database
PostgreSQL.
Redis for caching.
Database migrations.
Frontend
React.
TypeScript.
Vite.
Tailwind CSS.
Modern component architecture.
Visualization
Recharts.
Dashboard analytics.
Ranking and evaluation charts.
DevOps
Docker.
Docker Compose.
Nginx.
Environment variables.
CI/CD.
Automated testing.

Use compatible and stable package versions. Document all dependencies.

PART 4: DATABASE DESIGN

Design a complete normalized relational database.

Include these entities:

Users
id
username
email
password_hash
profile_image
biography
reputation
role
is_active
created_at
updated_at
Questions
id
user_id
title
body
language
category_id
status
views_count
votes_count
created_at
updated_at
Answers
id
question_id
user_id
answer_text
is_accepted
votes_count
created_at
updated_at
Categories
id
name
description
parent_category_id
Tags
id
name
description
Question Tags
question_id
tag_id
Votes
id
user_id
question_id
answer_id
vote_type
created_at
Comments
id
user_id
question_id
answer_id
content
created_at
Search Queries
id
user_id
query_text
language
created_at
Search Results
id
query_id
question_id
retrieval_score
semantic_score
ranking_score
ranking_position
Relevance Judgments
id
query_id
candidate_question_id
relevance_grade
Model Registry
id
model_name
model_version
model_type
model_path
evaluation_metrics
created_at
Notifications
id
user_id
notification_type
content
is_read
created_at

Define:

Primary keys.
Foreign keys.
Unique constraints.
Indexes.
Cascading behavior.
Relationships.
Database migrations.
PART 5: NLP PREPROCESSING

Implement a multilingual preprocessing pipeline.

Features:

Language detection.
Unicode normalization.
Arabic text normalization.
English text normalization.
Tokenization.
Optional stopword removal.
Punctuation handling.
Text cleaning.
Duplicate question detection.
Keyword extraction.
Query normalization.

Arabic preprocessing must handle:

Arabic character variations.
Alef normalization.
Ya and Alef Maqsura normalization.
Diacritics.
Tatweel.
Arabic and English mixed text.
Arabic technical terminology.

Important: Do not aggressively remove stopwords from semantic model inputs. Maintain separate preprocessing configurations for lexical retrieval and semantic encoding.

PART 6: HYBRID INFORMATION RETRIEVAL ENGINE

This is the core research and engineering component.

Implement a multi-stage retrieval pipeline.

STAGE 1: USER QUERY

Accept a natural language question.

Example:

"How can I detect vulnerabilities and hacking attempts in a network?"

Normalize and preprocess the query.

STAGE 2: LEXICAL RETRIEVAL

Implement two independent retrieval methods.

A. BM25
Index all question titles and bodies.
Calculate BM25 relevance scores.
Retrieve the Top 50 candidate questions.
Store their scores.
B. TF-IDF
Generate TF-IDF representations.
Calculate cosine similarity.
Retrieve the Top 50 candidate questions.
Store their scores.
C. Candidate Fusion
Merge both candidate lists.
Remove duplicates.
Preserve retrieval source and scores.
Use configurable candidate limits.
Consider Reciprocal Rank Fusion as an optional fusion method.

The result should be a unified candidate set.

STAGE 3: SEMANTIC SIMILARITY USING SIAMESE NETWORK

Develop a Siamese Neural Network for semantic similarity.

Architecture

Use a shared-weight encoder architecture.

Inputs:

User Question.
Candidate Question.

Process:

Encode the user query.
Encode each candidate question.
Generate vector embeddings.
Calculate cosine similarity.
Produce semantic relevance scores.
Model Requirements
PyTorch implementation.
Sentence Transformers integration.
Multilingual pretrained encoder.
Arabic and English support.
Shared encoder weights.
Positive and negative training pairs.
Contrastive Loss or Triplet Loss.
Validation and test datasets.
Model checkpointing.
Embedding caching.
Inference optimization.

Evaluate suitable multilingual models, including:

paraphrase-multilingual-mpnet-base-v2.
multilingual-e5 models.
Other suitable multilingual sentence embedding models.

Select the model based on experimental evaluation, not assumptions.

Training Dataset

Prepare:

Positive question pairs.
Negative question pairs.
Hard negative examples.
Semantically similar questions.
Semantically unrelated questions.

Avoid data leakage between training, validation, and testing.

Output:

A semantic similarity score for each candidate.

STAGE 4: FEATURE ENGINEERING

Generate a structured feature vector for every query-candidate pair.

Include:

BM25 score.
TF-IDF cosine similarity.
Siamese semantic similarity.
Word overlap.
Character n-gram similarity.
Query-title similarity.
Query-body similarity.
Keyword matching.
Question length.
Language match.
Category match.
Tag overlap.
Question quality features.
Historical relevance signals, when available.

Ensure all features are calculated consistently during training and inference.

Do not introduce data leakage from future information.

STAGE 5: LEARNING TO RANK USING LIGHTGBM LAMBDAMART

Implement LightGBM Learning-to-Rank.

Use:

objective = lambdarank.
group information for each original query.
relevance grades from 0 to 3.
NDCG evaluation.
configurable hyperparameters.

Example relevance grades:

0 = Not relevant.
1 = Slightly relevant.
2 = Relevant.
3 = Highly relevant.

Training process:

Load query-candidate training groups.
Extract ranking features.
Prepare relevance labels.
Split data by query.
Train LambdaMART.
Validate the model.
Tune hyperparameters.
Save the trained model.
Load the model during inference.

Output:

A final predicted ranking score for every candidate question.

STAGE 6: FINAL RANKING

Sort candidates by their LambdaMART predictions.

Return the Top 10 most relevant questions.

Retrieve their corresponding answers from PostgreSQL.

Include accepted answers where available.

Do not confuse semantic similarity with probability or factual correctness. Label scores appropriately.

PART 7: COMPLETE SEARCH API

Implement:

POST /api/v1/search

Request:

{ "query": "How can I detect vulnerabilities in a network?", "language": "en", "top_k": 10 }

Response:

{ "query": "How can I detect vulnerabilities in a network?", "total_candidates": 50, "results": [ { "rank": 1, "question_id": 101, "title": "How can I scan a network for security vulnerabilities?", "semantic_score": 0.94, "ranking_score": 0.97, "accepted_answer": { "answer_id": 501, "text": "Example answer..." } } ] }

Implement additional endpoints:

POST /api/v1/questions GET /api/v1/questions GET /api/v1/questions/{id} PUT /api/v1/questions/{id} DELETE /api/v1/questions/{id}

POST /api/v1/answers GET /api/v1/questions/{id}/answers PUT /api/v1/answers/{id} DELETE /api/v1/answers/{id}

POST /api/v1/votes POST /api/v1/comments

GET /api/v1/categories GET /api/v1/tags

POST /api/v1/auth/register POST /api/v1/auth/login POST /api/v1/auth/logout GET /api/v1/users/me

GET /api/v1/admin/dashboard GET /api/v1/admin/models GET /api/v1/admin/analytics

GET /api/v1/health

Implement API validation, pagination, filtering, rate limiting, authorization, and consistent error responses.

PART 8: FRONTEND DEVELOPMENT

Build a complete modern responsive user interface.

Design inspiration:

Stack Overflow.
GitHub.
Modern SaaS dashboards.

Use a professional visual identity, consistent typography, responsive layouts, accessible controls, and reusable components.

8.1 Home Page

Include:

Navigation bar.
Logo.
Search input.
Ask Question button.
Popular questions.
Recent questions.
Categories.
Trending tags.
Login and registration.
8.2 Intelligent Search Page

This is the most important page.

Include:

Large search input.
Submitted query.
Search loading state.
Search results.
Top 10 ranked questions.
Relevance score.
Semantic score.
Accepted answer.
Category and tags.
Link to original question.
Pagination or load more.
Feedback buttons.

Provide a clear visual distinction between the question and its answer.

8.3 Question Details Page

Include:

Question title.
Question body.
Author.
Tags.
Votes.
Views.
Answers.
Accepted answer.
Comments.
Related questions.
Add answer form.
8.4 Ask Question Page

Include:

Question title input.
Rich text editor.
Tags selector.
Category selector.
Preview.
Submit button.

Before publishing, run semantic duplicate detection and display similar existing questions.

8.5 User Profile

Include:

User information.
Reputation.
Questions.
Answers.
Votes.
Activity history.
8.6 Admin Dashboard

Include:

Total users.
Total questions.
Total answers.
Search volume.
Most searched questions.
Search success rate.
Model performance.
Retrieval statistics.
Ranking metrics.
Model versions.
System health.
PART 9: AUTHENTICATION AND AUTHORIZATION

Implement secure authentication.

Requirements:

Password hashing using Argon2 or bcrypt.
Secure session or token management.
Access control.
Role-based authorization.
User registration.
Login.
Logout.
Password reset workflow.
Email verification where configured.
Account management.

Roles:

Guest.
Registered User.
Moderator.
Administrator.

Apply least-privilege principles.

PART 10: ADMINISTRATION AND MODEL MANAGEMENT

Create an administration interface for:

Managing users.
Managing questions.
Managing answers.
Managing categories.
Managing tags.
Reviewing reports.
Viewing search logs.
Monitoring model versions.
Uploading training datasets.
Running model evaluation.
Activating model versions.
Viewing performance metrics.

Separate training operations from live inference.

Never automatically replace a production model without validation and approval.

PART 11: DATASET AND TRAINING PIPELINE

Create a complete data preparation system.

Support importing datasets from:

CSV.
JSON.
JSONL.
PostgreSQL.
Public question-answer datasets where licensing permits.

Required fields:

question_id.
question_title.
question_body.
answer_text.
category.
language.
tags.
relevance labels where available.

Implement:

Data cleaning.
Duplicate detection.
Missing-value handling.
Language classification.
Positive pair generation.
Negative pair generation.
Hard negative mining.
Dataset splitting.
Label validation.
Dataset versioning.

Provide scripts for:

Preparing the dataset.
Training the Siamese Network.
Extracting embeddings.
Training LambdaMART.
Evaluating retrieval.
Evaluating ranking.
Exporting models.

Use real labeled data for genuine evaluation. Synthetic data may only be used for demonstrations and initial integration tests.

PART 12: MODEL EVALUATION AND RESEARCH EXPERIMENTS

Evaluate each method separately and together.

Compare:

Experiment A: BM25 only.

Experiment B: TF-IDF only.

Experiment C: BM25 + TF-IDF.

Experiment D: Siamese Network only.

Experiment E: BM25 + TF-IDF + Siamese Network.

Experiment F: BM25 + TF-IDF + Siamese Network + LightGBM LambdaMART.

Metrics:

Retrieval:

Precision@5.
Precision@10.
Recall@10.
Recall@50.
Hit Rate@10.

Ranking:

NDCG@5.
NDCG@10.
MRR.
MAP@10.

Performance:

Average query latency.
P95 latency.
Throughput.
Memory usage.
Embedding generation time.

Provide:

Comparison tables.
Performance charts.
Confusion analysis where applicable.
Error analysis.
Ablation studies.
Arabic versus English evaluation.
Recommendations for improving the models.

Never fabricate metrics or claim improvements without actual experiments.

PART 13: SECURITY AND RELIABILITY

Implement:

Input validation.
SQL injection protection.
XSS protection.
CSRF protection where applicable.
Secure password storage.
API rate limiting.
Authentication middleware.
Authorization checks.
Secure CORS configuration.
Secrets management.
Audit logging.
Database backups.
Error handling.
Data validation.
Dependency vulnerability checks.

For the network security question domain, design the platform to support legitimate defensive cybersecurity knowledge, such as vulnerability management, intrusion detection, monitoring, and incident response.

PART 14: PERFORMANCE AND SCALABILITY

Optimize the system using:

Precomputed embeddings.
Embedding caching.
Efficient batch inference.
Database indexing.
Redis caching.
Search indexing.
Asynchronous API operations where appropriate.
Pagination.
Background jobs.
Model loading at application startup.
Configurable candidate limits.

Avoid recomputing embeddings for every search request.

Support future scaling to millions of questions through appropriate indexing and distributed search infrastructure.

PART 15: TESTING

Create comprehensive tests.

Unit Tests
Text preprocessing.
BM25 retrieval.
TF-IDF retrieval.
Semantic similarity.
Feature extraction.
LambdaMART inference.
Ranking.
Database operations.
Integration Tests
Search pipeline.
Question creation.
Answer creation.
Authentication.
Database integration.
Frontend/backend communication.
End-to-End Tests
User registration.
User login.
Question submission.
Intelligent search.
Displaying answers.
Voting.
Accepting answers.
Admin operations.

Include performance tests and realistic test datasets.

PART 16: PROJECT STRUCTURE

Create a clean modular folder structure similar to:

project/ │ ├── backend/ │ ├── app/ │ │ ├── api/ │ │ ├── core/ │ │ ├── database/ │ │ ├── models/ │ │ ├── schemas/ │ │ ├── services/ │ │ ├── repositories/ │ │ ├── middleware/ │ │ └── main.py │ │ │ ├── ai_engine/ │ │ ├── preprocessing/ │ │ ├── retrieval/ │ │ │ ├── bm25.py │ │ │ ├── tfidf.py │ │ │ └── fusion.py │ │ ├── semantic/ │ │ │ ├── siamese_network.py │ │ │ ├── embeddings.py │ │ │ └── similarity.py │ │ ├── ranking/ │ │ │ ├── feature_engineering.py │ │ │ └── lambdamart.py │ │ ├── training/ │ │ ├── evaluation/ │ │ └── inference/ │ │ │ ├── tests/ │ ├── scripts/ │ ├── requirements.txt │ └── Dockerfile │ ├── frontend/ │ ├── src/ │ │ ├── components/ │ │ ├── pages/ │ │ ├── layouts/ │ │ ├── hooks/ │ │ ├── services/ │ │ ├── contexts/ │ │ ├── types/ │ │ └── App.tsx │ ├── package.json │ └── Dockerfile │ ├── data/ │ ├── raw/ │ ├── processed/ │ ├── training/ │ └── evaluation/ │ ├── models/ │ ├── siamese/ │ └── ranking/ │ ├── deployment/ │ ├── docker-compose.yml │ └── nginx/ │ ├── docs/ │ ├── architecture.md │ ├── database.md │ ├── api.md │ └── research.md │ ├── .env.example ├── .gitignore └── README.md

You may improve this structure if necessary.

PART 17: DOCUMENTATION

Write comprehensive documentation.

Include:

Project overview.
Installation guide.
Architecture explanation.
Database documentation.
API documentation.
Model architecture.
Training instructions.
Dataset preparation.
Model evaluation.
Frontend setup.
Backend setup.
Docker deployment.
Troubleshooting.
Configuration reference.
Developer guide.

Use clear examples and actual execution commands.

PART 18: DEPLOYMENT

Create a working Docker Compose deployment containing:

Frontend.
Backend.
PostgreSQL.
Redis.
Search engine if required.
Background worker if required.

Provide:

Development configuration.
Production configuration.
Environment variables.
Database migration commands.
Model download and loading procedures.
Health checks.
Logging.
Backup procedures.
Deployment instructions.

Do not expose secrets in source code.

PART 19: ACCEPTANCE CRITERIA

The project is considered complete only when:

A user can register and log in.
A user can submit a question.
Questions are stored in PostgreSQL.
Questions are indexed for lexical retrieval.
BM25 works correctly.
TF-IDF works correctly.
Siamese Network produces semantic similarity scores.
LightGBM LambdaMART ranks candidate questions.
The complete hybrid pipeline works end to end.
The system returns the Top 10 relevant questions.
Corresponding answers are displayed.
Accepted answers are clearly identified.
Users can submit answers.
Users can vote.
Users can manage their profiles.
Administrators can manage the platform.
Search logs and analytics work.
Model evaluation scripts execute successfully.
Automated tests pass.
Docker deployment works.
Documentation is complete.
Arabic and English queries are supported and evaluated.
PART 20: EXECUTION INSTRUCTIONS

Follow these development rules strictly:

First inspect the available environment and existing project files.
Do not overwrite existing files without understanding their purpose.
Present the complete architecture.
Present the database schema.
Present the implementation roadmap.
Create the actual project files.
Implement working functionality, not placeholder code.
Integrate all modules.
Run the application.
Execute tests.
Fix errors before declaring completion.
Verify frontend/backend communication.
Verify database persistence.
Verify the actual ML inference pipeline.
Document all limitations.

Do not:

Return only conceptual explanations.
Return only code snippets.
Create fake AI functionality.
Replace Siamese Network with simple keyword matching.
Replace LambdaMART with manually assigned scores.
Return hardcoded search results.
Claim that a model has been trained if it has not.
Invent performance measurements.
Leave critical modules as TODO.
Hide errors.

If external datasets, credentials, or model files are unavailable, clearly identify the missing dependency and provide a reproducible method to obtain or configure it.

Use small, independently testable implementation stages.

After completing each stage, verify its functionality before continuing.

If the project is too large for one response, continue from the last completed file and phase without repeating previous work.

FINAL DELIVERABLE

Deliver a fully integrated, functional, documented, tested, and deployable AI-powered Question & Answer platform.

The central intelligent search architecture must be:

USER QUESTION | v NLP PREPROCESSING | v BM25 + TF-IDF | v TOP 50 CANDIDATE QUESTIONS | v SIAMESE NETWORK | v SEMANTIC SIMILARITY SCORES | v FEATURE ENGINEERING | v LIGHTGBM LAMBDAMART | v FINAL RANKING | v TOP 10 MOST RELEVANT QUESTIONS | v RETRIEVE AND DISPLAY ANSWERS

The final product must be a real working application, not merely a research notebook or demonstration.

Start now by analyzing the environment and presenting the system architecture, database design, project structure, and implementation roadmap. Then implement the complete project step by step.