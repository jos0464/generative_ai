# models.py
from django.db import models

class Dataset(models.Model):
    name = models.CharField(max_length=200)
    file = models.FileField(upload_to='datasets/')
    model_file = models.FileField(upload_to='models/', null=True, blank=True)
    feature_columns_json = models.TextField(null=True, blank=True)
    training_history_json = models.TextField(blank=True, null=True)
    encoders_pickle_path = models.CharField(max_length=500, null=True, blank=True)  # <--- nouveau champ
    uploaded_at = models.DateTimeField(auto_now_add=True)
    test_csv_file = models.FileField(upload_to='datasets/test/', null=True, blank=True)

    def __str__(self):
        return self.name
