from django.urls import path
from . import views

urlpatterns = [
    path('', views.dataset_list, name='dataset_list'),
    path('upload/', views.upload_dataset, name='upload_dataset'),
    path('view/<int:dataset_id>/', views.view_dataset, name='view_dataset'),
    path('clean/<int:dataset_id>/', views.clean_dataset, name='clean_dataset'),
    path('plot/<int:dataset_id>/', views.plot_dataset, name='plot_dataset'),
    path('delete/<int:dataset_id>/', views.delete_dataset, name='delete_dataset'),
    path('train_model/', views.train_model_view, name='train_model'),
    #path('train_model/<int:dataset_id>/', views.train_model_view, name='train_model'),
    path('save_model/<int:dataset_id>/', views.save_model_view, name='save_model'),
    path('use_model/<int:model_id>/', views.use_model, name='use_model'),
    # au lieu de ml/ml/train_model_test/...
    path('ml/train_model_test/<int:dataset_id>/', views.train_model_test_view, name='train_model_test'),
    path('dataset/<int:dataset_id>/create_test_csv/', views.create_test_csv, name='create_test_csv'),
]
