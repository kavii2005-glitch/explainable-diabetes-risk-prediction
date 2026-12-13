from django.contrib import admin
from django.urls import path
from diabetes import views

urlpatterns = [

    path("admin/", admin.site.urls),

    # Login / Logout
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),

    # Home / Prediction
    path("", views.home, name="home"),

    # Dashboard
    path("dashboard/", views.dashboard, name="dashboard"),

    # Patient Details
    path(
        "patient/<int:patient_id>/",
        views.patient_detail,
        name="patient_detail"
    ),

    # Prediction Details + SHAP
    path(
        "prediction/<int:prediction_id>/",
        views.prediction_detail,
        name="prediction_detail"
    ),
]