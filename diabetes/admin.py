from django.contrib import admin
from .models import Patient, Prediction


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ("name", "age", "created_at")
    search_fields = ("name",)


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = (
        "patient",
        "prediction",
        "probability",
        "created_at",
    )
    list_filter = ("prediction",)
    search_fields = ("patient__name",)