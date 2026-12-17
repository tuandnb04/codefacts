"""Tests for Django ORM db_accesses extraction."""

from tests.conftest import ExtractFn

_ABSTRACT_HIERARCHY = """from django.db import models

class OrderedModel(models.Model):
    sort_order = models.IntegerField(null=True)
    class Meta:
        abstract = True
    def get_base_queryset(self):
        raise NotImplementedError()
    def delete(self):
        qs = self.get_base_queryset()
        qs.filter(sort_order__gt=self.sort_order).update(sort_order=0)

class Tag(models.Model):
    name = models.CharField(max_length=20)

class Alpha(OrderedModel):
    tags = models.ManyToManyField(Tag)
    status = models.CharField(max_length=20)
    def get_base_queryset(self):
        return Alpha.objects.all()

class Beta(OrderedModel):
    def get_base_queryset(self):
        return Beta.objects.all()
"""


def test_django_orm_whitelist(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/apps.py": "name = 'shop'\n",
            "shop/models.py": """from django.db import models

class AuditEvent(models.Model):
    user = models.ForeignKey("User", on_delete=models.CASCADE)
    is_active = models.BooleanField(default=True)

class ShoppingCart(models.Model):
    token = models.UUIDField(primary_key=True)
    email = models.EmailField()
""",
            "shop/views.py": """from shop.models import AuditEvent, ShoppingCart

def run(cart: ShoppingCart, dyn_model) -> None:
    AuditEvent.objects.using("replica").filter(user=1, is_active=True).update(is_active=False)
    ShoppingCart.objects.filter(pk__in=["a", "b"]).first()
    cart.save()
    dyn_model.objects.filter(id=1)
""",
        },
        tables=["public.shop_auditevent", "public.shop_shoppingcart"],
    )

    dbs = data["db_accesses"]
    assert {d["table"] for d in dbs} == {"public.shop_auditevent", "public.shop_shoppingcart"}
    ae_update = [d for d in dbs if d["table"] == "public.shop_auditevent"][0]
    assert ae_update["op"] == "write"
    assert "user_id" in ae_update["filter_columns"]
    assert "is_active = true" in ae_update["conditions"]

    cs_read = [d for d in dbs if d["table"] == "public.shop_shoppingcart" and d["op"] == "read"][0]
    assert cs_read["filter_columns"] == ["token"]
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_django_in_bulk_dict_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)
""",
            "shop/views.py": """from shop.models import Order

def run(keys: list[int], order: dict) -> None:
    orders = Order.objects.in_bulk(keys)
    _ = orders.get(1)
    _ = list(orders.values())
    _ = order.get("notes")
""",
        }
    )
    dbs = [d for d in data["db_accesses"] if d["table"] == "public.shop_order"]
    assert len(dbs) == 1
    assert dbs[0]["op"] == "read"


def test_django_m2m_through_delete(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class Coupon(models.Model):
    code = models.CharField(max_length=20)

class Order(models.Model):
    coupons = models.ManyToManyField(Coupon)
""",
            "shop/views.py": """from shop.models import Order

def run() -> None:
    qs = Order.coupons.through.objects.all()
    qs.delete()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.shop_order_coupons" and d["op"] == "write" for d in dbs)


def test_django_instance_save_and_refresh(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)

    def mark_paid(self) -> None:
        self.save()
        self.refresh_from_db()
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.app_order" and d["op"] == "write" for d in dbs)
    assert any(d["table"] == "public.app_order" and d["op"] == "read" for d in dbs)


def test_django_queryset_factory_function(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models
from django.db.models import QuerySet

class Order(models.Model):
    status = models.CharField(max_length=20)

def active_orders() -> QuerySet[Order]:
    return Order.objects.filter(status="active")

def run() -> None:
    active_orders().first()
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "public.app_order" and d["op"] == "read" and d["filter_columns"] == ["status"]
        for d in dbs
    )


def test_django_abstract_model_not_emitted(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha

def run(alpha: Alpha) -> None:
    Alpha(status="new").save()
    Alpha.objects.none()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.inventory_alpha" and d["op"] == "write" for d in dbs)
    assert not any(
        d["function"] == "OrderedModel.delete" and d["table"] == "public.inventory_beta"
        for d in dbs
    )


def test_django_annotated_alias_excluded_from_filters(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha

def run() -> None:
    Alpha.objects.annotate(computed=1).filter(computed__isnull=True, status="ok").first()
""",
        }
    )
    alpha_reads = [
        d
        for d in data["db_accesses"]
        if d["table"] == "public.inventory_alpha" and "status" in d["filter_columns"]
    ]
    assert alpha_reads and "computed" not in alpha_reads[0]["filter_columns"]


def test_django_m2m_add_writes_join_table(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha, Tag

def run(alpha: Alpha, tag: Tag) -> None:
    alpha.tags.add(tag)
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.inventory_alpha_tags" and d["op"] == "write" for d in dbs)
    assert not any(d["table"] == "public.inventory_tag" for d in dbs)


def test_django_dynamic_raw_sql_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha

def run(dyn_sql: str) -> None:
    Alpha.objects.raw(dyn_sql)
""",
        }
    )
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_django_class_model_binding(extract: ExtractFn) -> None:
    data = extract(
        {
            "loaders/models.py": """from django.db import models

class SomeModel(models.Model):
    code = models.CharField(max_length=20)

class BaseLoader:
    model = None
    def load(self):
        return self.model.objects.filter(code="x").first()

class ChildLoader(BaseLoader):
    model = SomeModel
"""
        }
    )
    assert any(
        d["table"] == "public.loaders_somemodel" and d["filter_columns"] == ["code"]
        for d in data["db_accesses"]
    )


def test_django_same_name_models_isolated(extract: ExtractFn) -> None:
    data = extract(
        {
            "app_a/__init__.py": "",
            "app_b/__init__.py": "",
            "app_a/models.py": """from django.db import models

class Order(models.Model):
    a_only = models.CharField(max_length=32)
    class Meta:
        db_table = 'a_orders'
""",
            "app_b/models.py": """from django.db import models

class Order(models.Model):
    b_only = models.CharField(max_length=32)
    class Meta:
        db_table = 'b_orders'
""",
            "app_a/views.py": """from app_a.models import Order

def list_a():
    return list(Order.objects.filter(a_only='x'))

def dict_false_positive():
    order_map = {}
    order_map.update({'k': 'v'})
""",
            "app_b/views.py": """from app_b.models import Order

def list_b():
    return list(Order.objects.filter(b_only='y'))
""",
        }
    )
    dbs = data["db_accesses"]
    assert [d["table"] for d in dbs if d["file"].endswith("app_a/views.py")] == ["public.a_orders"]
    assert [d["table"] for d in dbs if d["file"].endswith("app_b/views.py")] == ["public.b_orders"]
    assert not any(d["op"] == "write" and d["file"].endswith("app_a/views.py") for d in dbs)


def test_django_unknown_model_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "empty_dj.py": """from django.db import models

def fetch_unknown():
    return GhostModel.objects.filter(id=1).first()
"""
        }
    )
    assert data["db_accesses"] == []

    assert any(u["file"] == "empty_dj.py" and u["kind"] == "db_access" for u in data["unresolved"])


def test_django_negated_exclude_and_q_omit_conditions(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)
""",
            "shop/views.py": """from django.db.models import Q
from shop.models import Order

def run() -> None:
    Order.objects.exclude(status="cancelled").all()
    Order.objects.filter(~Q(status="deleted")).all()
""",
        }
    )
    dbs = data["db_accesses"]
    assert len(dbs) == 2
    for row in dbs:
        assert row["filter_columns"] == ["status"]
        assert row["conditions"] == []


def test_django_root_level_model_table_name(extract: ExtractFn) -> None:
    data = extract(
        {
            "models.py": """from django.db import models

class RootOrder(models.Model):
    status = models.CharField(max_length=20)

def run() -> None:
    RootOrder.objects.filter(status="open").first()
"""
        }
    )
    assert [d["table"] for d in data["db_accesses"]] == ["public.rootorder"]


def test_django_non_write_method_prefix(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)

    def create_context(self) -> dict:
        return {"v": self.status}
""",
            "app/views.py": """from app.models import Order

def run() -> None:
    Order.objects.create_context()
""",
        }
    )
    assert not any(d["op"] == "write" for d in data["db_accesses"])


def test_django_decorated_write_method(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models, transaction

class Order(models.Model):
    status = models.CharField(max_length=20)
    metadata = models.JSONField(default=dict)

    @transaction.atomic
    def mark_paid(self) -> None:
        self.save()

    def store_metadata(self) -> None:
        self.metadata.update({"k": "v"})
""",
            "app/views.py": """from app.models import Order

def run(order: Order) -> None:
    order.mark_paid()
    order.store_metadata()
""",
        }
    )
    view_writes = [
        d
        for d in data["db_accesses"]
        if d["file"] == "app/views.py" and d["table"] == "public.app_order" and d["op"] == "write"
    ]
    assert len(view_writes) == 1
    assert view_writes[0]["line"] == 4


def test_django_manager_and_custom_pk(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class SecretManagerField(models.CharField):
    pass

class User(models.Model):
    email = models.EmailField()

class Profile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, primary_key=True)
    secret_ref = SecretManagerField(max_length=64)

class CustomItem(models.Model):
    code = models.CharField(max_length=32, primary_key=True, db_column="custom_pk")
""",
            "app/views.py": """from app.models import CustomItem, Profile

def run() -> None:
    Profile.objects.filter(pk=1).first()
    CustomItem.objects.filter(pk="x").first()
""",
        }
    )
    by_tbl = {d["table"]: d for d in data["db_accesses"] if d["file"] == "app/views.py"}
    assert by_tbl["public.app_profile"]["filter_columns"] == ["user_id"]
    assert by_tbl["public.app_customitem"]["filter_columns"] == ["custom_pk"]


def test_django_meta_model_bindings(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Alpha(models.Model):
    name = models.CharField(max_length=20)

class Beta(models.Model):
    name = models.CharField(max_length=20)
""",
            "app/types.py": """from app.models import Alpha, Beta

class AlphaType:
    class Meta:
        model = Alpha

class BetaType:
    class Meta:
        model = Beta
""",
        }
    )
    assert data["db_accesses"] == []


def test_django_fk_instance_methods_and_multihop_joins(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class User(models.Model):
    email = models.EmailField()

class Product(models.Model):
    owner = models.ForeignKey(User, on_delete=models.CASCADE)

class Sku(models.Model):
    product = models.ForeignKey(Product, on_delete=models.CASCADE)
    def is_shippable(self) -> bool:
        return True

class Line(models.Model):
    sku = models.ForeignKey(Sku, on_delete=models.CASCADE)
    def check(self) -> None:
        self.sku.is_shippable()
        self.sku.save()
""",
            "shop/views.py": """from shop.models import Line

def run() -> None:
    Line.objects.filter(sku__product__owner__email="a@b.com").first()
""",
        }
    )
    dbs = data["db_accesses"]
    assert not any(
        d["function"] == "Line.check" and d["table"] == "public.shop_sku" and d["op"] == "read"
        for d in dbs
    )
    assert any(
        d["function"] == "Line.check" and d["table"] == "public.shop_sku" and d["op"] == "write"
        for d in dbs
    )
    by_tbl = {d["table"]: d for d in dbs if d["file"] == "shop/views.py"}
    assert by_tbl["public.shop_product"]["join_columns"] == ["id", "owner_id"]
    assert by_tbl["public.shop_user"]["join_columns"] == ["id"]


def test_django_non_orm_cache_delete_not_guessed(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Cache(models.Model):
    key = models.CharField(max_length=50)
""",
            "other/util.py": """def clear_it(cache) -> None:
    cache.delete("k")
""",
        }
    )
    assert data["db_accesses"] == []


def test_django_chained_lookups_and_jsonfield(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    created_at = models.DateTimeField()
    metadata = models.JSONField()
""",
            "app/views.py": """from app.models import Order

def f() -> None:
    Order.objects.filter(created_at__date__gte="2025-01-01", metadata__source="web").all()
""",
        }
    )
    view_reads = [d for d in data["db_accesses"] if d["file"] == "app/views.py"]
    assert len(view_reads) == 1
    assert sorted(view_reads[0]["filter_columns"]) == ["created_at", "metadata"]
    assert view_reads[0]["conditions"] == []


def test_django_super_queryset_method(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class OrderQuerySet(models.QuerySet["Order"]):
    def active(self):
        return super().get_queryset().filter(status="open")

class Order(models.Model):
    status = models.CharField(max_length=20)
    objects = OrderQuerySet.as_manager()
""",
        }
    )
    assert any(
        d["file"] == "app/models.py"
        and d["function"] == "OrderQuerySet.active"
        and d["table"] == "public.app_order"
        and d["filter_columns"] == ["status"]
        for d in data["db_accesses"]
    )


def test_django_rawsql_and_extra_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Item(models.Model):
    name = models.CharField(max_length=50)
""",
            "svc.py": """from django.db.models.expressions import RawSQL
from app.models import Item

def run() -> None:
    Item.objects.extra(where=["1=1"]).all()
    Item.objects.annotate(v=RawSQL("SELECT 1", [])).all()
""",
        }
    )
    unres_reasons = [u["reason"] for u in data["unresolved"] if u["kind"] == "db_access"]
    assert any(".extra(" in r for r in unres_reasons)
    assert any("RawSQL(" in r for r in unres_reasons)


def test_django_async_queryset_and_q_tuple(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)
""",
            "svc.py": """from django.db.models import Q
from app.models import Order

async def run(order: Order) -> None:
    await Order.objects.aget(status="open")
    await Order.objects.acreate(status="new")
    await Order.objects.filter(Q(("status", "old"))).aupdate(status="done")
    await order.asave()
    await order.adelete()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "public.app_order"
        and d["op"] == "write"
        and d["conditions"] == ["status = 'old'"]
        for d in dbs
    )
    assert sum(1 for d in dbs if d["table"] == "public.app_order" and d["op"] == "write") >= 4
