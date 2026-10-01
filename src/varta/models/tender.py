from decimal import Decimal

from pydantic import AliasChoices, AliasPath, AwareDatetime, BaseModel, ConfigDict, Field

# Сума в форматі джерела (число або рядок); переведення в копійки виконує парсер
type RawAmount = Decimal | str


class _ApiModel(BaseModel):
    """Базова модель для розбору неструктурованих відповідей API."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Unit(_ApiModel):
    """Одиниця виміру позиції."""

    code: str | None = None
    name: str | None = None


class Item(_ApiModel):
    """Номенклатурна позиція предмета закупівлі."""

    item_id: str | None = Field(default=None, validation_alias=AliasChoices("id", "item_id"))
    description: str | None = None
    quantity: Decimal | None = None
    unit: Unit | None = None
    unit_value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("unit", "value", "amount"), "unit_value_amount")
    )
    classification_id: str | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("classification", "id"), "classification_id")
    )
    related_lot: str | None = Field(default=None, validation_alias=AliasChoices("relatedLot", "related_lot"))


class SupplierRef(_ApiModel):
    """Ідентифікатор та реєстраційні атрибути постачальника в рішенні (award)."""

    id: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "id"), "id"))
    scheme: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "scheme"), "scheme"))
    scale: str | None = None
    region: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("address", "region"), "region"))
    name: str | None = None  # Юридичне найменування або ПІБ постачальника


class TendererRef(_ApiModel):
    """Ідентифікатор учасника, що подав пропозицію."""

    id: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "id"), "id"))


class Bid(_ApiModel):
    """Тендерна пропозиція учасника."""

    tenderers: list[TendererRef] = Field(default_factory=list)


class Award(_ApiModel):
    """Рішення кваліфікації / намір укласти договір."""

    status: str | None = None
    value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amount"), "value_amount")
    )
    suppliers: list[SupplierRef] = Field(default_factory=list)


class Contract(_ApiModel):
    """Договір про закупівлю."""

    status: str | None = None
    value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amount"), "value_amount")
    )
    amount_net: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amountNet"), "amount_net")
    )
    date_signed: AwareDatetime | None = Field(default=None, validation_alias=AliasChoices("dateSigned", "date_signed"))


class CauseDetails(_ApiModel):
    """Підстава застосування неконкурентної процедури закупівлі."""

    code: str
    scheme: str | None = None
    title: str | None = None


class TenderValue(_ApiModel):
    """Заявлена очікувана вартість процедури без перерахунку податків."""

    amount: RawAmount | None = None
    currency: str | None = None
    vat_included: bool | None = Field(
        default=None, validation_alias=AliasChoices("valueAddedTaxIncluded", "vat_included")
    )


class ProcuringEntity(_ApiModel):
    """Замовник процедури закупівлі."""

    identifier_id: str | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("identifier", "id"), "identifier_id")
    )
    scheme: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "scheme"), "scheme"))
    region: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("address", "region"), "region"))
    kind: str | None = None
    name: str | None = None  # Офіційне найменування юридичної особи


class Lot(_ApiModel):
    """Окремий лот багатолотової процедури."""

    id: str | None = None
    status: str | None = None
    value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amount"), "value_amount")
    )


class TenderRaw(_ApiModel):
    """Вміст сутності тендера з відповіді GET /tenders/{id}."""

    id: str
    ocid: str | None = None
    tender_id: str | None = Field(default=None, validation_alias=AliasChoices("tenderID", "tender_id"))
    status: str | None = None
    procurement_method: str | None = Field(
        default=None, validation_alias=AliasChoices("procurementMethod", "procurement_method")
    )
    procurement_method_type: str | None = Field(
        default=None, validation_alias=AliasChoices("procurementMethodType", "procurement_method_type")
    )
    main_procurement_category: str | None = Field(
        default=None, validation_alias=AliasChoices("mainProcurementCategory", "main_procurement_category")
    )
    date: AwareDatetime | None = None
    date_created: AwareDatetime | None = Field(
        default=None, validation_alias=AliasChoices("dateCreated", "date_created")
    )
    date_modified: AwareDatetime | None = Field(
        default=None, validation_alias=AliasChoices("dateModified", "date_modified")
    )
    value: TenderValue | None = None
    procuring_entity: ProcuringEntity | None = Field(
        default=None, validation_alias=AliasChoices("procuringEntity", "procuring_entity")
    )
    items: list[Item] = Field(default_factory=list)
    bids: list[Bid] = Field(default_factory=list)
    awards: list[Award] = Field(default_factory=list)
    contracts: list[Contract] = Field(default_factory=list)
    cause_details: CauseDetails | None = Field(
        default=None, validation_alias=AliasChoices("causeDetails", "cause_details")
    )
    lots: list[Lot] = Field(default_factory=list)
