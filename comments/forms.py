from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.forms import UserCreationForm

User = get_user_model()


class CreatorRegistrationForm(UserCreationForm):
    email = forms.EmailField(
        required=True,
        help_text="Required. A valid email address.",
        widget=forms.EmailInput(attrs={'class': 'form-control', 'placeholder': 'creator@example.com'}),
    )

    class Meta:
        model = User
        fields = ("username", "email")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field_name, field in self.fields.items():
            field.widget.attrs.setdefault('class', 'form-control')

    def clean_email(self):
        email = self.cleaned_data.get("email", "").strip().lower()
        if email and User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email address already exists.")
        return email
from django import forms


class CommentFilterForm(forms.Form):
    q = forms.CharField(label="Text, author or ID", max_length=200, required=False)
    category = forms.ChoiceField(label="Category", required=False)
    language = forms.ChoiceField(label="Language or script", required=False)
    status = forms.ChoiceField(label="Moderation status", required=False)
    review_status = forms.ChoiceField(
        label="Human review", required=False,
        choices=[("", "Any"), ("pending", "Needs review"), ("completed", "Reviewed by a moderator")],
    )
    min_score = forms.DecimalField(label="Min. model score (%)", min_value=0, max_value=100, required=False)
    max_score = forms.DecimalField(label="Max. model score (%)", min_value=0, max_value=100, required=False)
    from_date = forms.DateField(label="Published from", widget=forms.DateInput(attrs={"type": "date"}), required=False)
    to_date = forms.DateField(label="Published through", widget=forms.DateInput(attrs={"type": "date"}), required=False)

    def __init__(self, *args, **kwargs):
        from .models import MODERATION_STATUS_CHOICES, TOXICITY_CATEGORY_CHOICES

        super().__init__(*args, **kwargs)
        self.fields["category"].choices = [("", "Any category"), *TOXICITY_CATEGORY_CHOICES]
        self.fields["status"].choices = [("", "Any status"), *MODERATION_STATUS_CHOICES]
        languages = ("English", "Telugu", "Hybrid", "Telugu script", "Mixed script", "Unconfirmed")
        self.fields["language"].choices = [("", "Any language"), *((name, name) for name in languages)]
        self.fields["q"].widget.attrs["placeholder"] = "Search comments or authors"
        for field in self.fields.values():
            field.widget.attrs["class"] = "form-control"

    def clean(self):
        data = super().clean()
        for first, last in (("min_score", "max_score"), ("from_date", "to_date")):
            if data.get(first) is not None and data.get(last) is not None and data[first] > data[last]:
                self.add_error(last, "Enter a value greater than or equal to the start.")
        return data
