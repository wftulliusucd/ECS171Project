# ECS171Project

AI Disclaimer: AI was used in debugging some of the code in this project. Any experimental design or further analysis of results will be done by humans (the group members)

1. In your python environment, install the requirements: 
`pip install -r requirements.txt`

2. run the main.py file or use the Results.ipynb (with necessary imports) to test any methods, 
results will be written to the files: "rq1_results.txt", "rq2_noise_results.txt", "rq2_feature_removal_results.txt",
and "rq3_feature_rotation_results.txt" by default. 

3. To run the experiment with or without the PageValues feature, each pipeline inside the RQ experiment files has a paramater you can set True/False. 
Example: https://github.com/wftulliusucd/ECS171Project/blob/ca7ea9b99a6d03e60ec909f40975d6f04ea48ee0/experiment/RQ2.py#L70         
pipeline = create_model_pipeline(model,X_train_noisy,scale_numerical=scale,include_page_values=True)

Web demo link: https://drive.google.com/file/d/1x2VIzwHn9OMXCjwk-q4mM1-aQP1445Bq/view?usp=drive_link
