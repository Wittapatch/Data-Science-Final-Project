# Data Science Project

## Resources
- [Google Drive folder](https://drive.google.com/drive/folders/1NvJAgX-xX3E0MsqlqIx5_ITzj2H69iOm?usp=drive_link)
- [YouTube video](https://youtu.be/26flcfFOOPY?si=NUaYbm_qd_LCYX0x)
## How to use the program
- Download the files
- Manual data loading
	- Move [ScopusData2018-2023.zip](https://drive.google.com/drive/folders/14QccbuPKigSKFnuN1WYKQU_53hmB7r4w?usp=sharing) to the same folder
	- Run dataloading.ipynb (Handles Scopus data)
	- Run extraloading.ipynb (Adds on OpenAlex data). It will take some time Caution!!! you have to create a pyalex account and then add your email by running this in your vscode terminal `$env:OPENALEX_MAILTO = "you@example.com".`
- To save time, data loading has already been done for you.
	- The data is given in /exports/research_papers_full_with_metrics.csv
	- Note please loading the folder exports into your folder or workspace.

### Data module
- Given in edaanalysis.ipynb
### AI module
- Given in aimodel.py. There is no need to run this code, as it is used in scopus_dashboard.py.
### Visualization module
- This code is used to interact with the AI module and see the visualization.
- In the Terminal, type `streamlit run scopus_dashboard.py`
