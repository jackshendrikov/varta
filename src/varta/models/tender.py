from decimal import Decimal

from pydantic import AliasChoices, AliasPath, AwareDatetime, BaseModel, ConfigDict, Field

# Сума в тому вигляді, як опублікована API: буває і число, і рядок; переведення в копійки - відповідальність парсера.
RawAmount = Decimal | str


class _ApiModel(BaseModel):
    """Базова модель для розбору відповіді API: невідомі ключі ігноруються, а не призводять до помилки валідації."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Unit(_ApiModel):
    """Одиниця виміру позиції. Для розрахунків використовується code (UN/CEFACT), name лишається довідковим полем."""

    code: str | None = None
    name: str | None = None


class Item(_ApiModel):
    """Позиція процедури закупівлі."""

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
    """Постачальник у рішенні про намір укласти договір."""

    id: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "id"), "id"))
    scheme: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "scheme"), "scheme"))
    scale: str | None = None
    region: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("address", "region"), "region"))
    # Назва/ПІБ постачальника з конкретного award - не плутати з procuringEntity.contactPoint.name (CORE-8)
    name: str | None = Field(default=None)


class TendererRef(_ApiModel):
    """Учасник, що подав пропозицію. Ідентифікатор потрібен для підрахунку унікальних учасників."""

    id: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "id"), "id"))


class Bid(_ApiModel):
    """Пропозиція учасника. У консорціумі tenderers має кілька записів; замаскована пропозиція - без identifier.id."""

    tenderers: list[TendererRef] = Field(default_factory=list)


class Award(_ApiModel):
    """Рішення про намір укласти договір."""

    status: str | None = None
    value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amount"), "value_amount")
    )
    suppliers: list[SupplierRef] = Field(default_factory=list)


class Contract(_ApiModel):
    """Договір за процедурою. В агрегати TenderRow враховуються лише договори зі статусом active."""

    status: str | None = None
    value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amount"), "value_amount")
    )
    amount_net: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amountNet"), "amount_net")
    )
    date_signed: AwareDatetime | None = Field(default=None, validation_alias=AliasChoices("dateSigned", "date_signed"))


class CauseDetails(_ApiModel):
    """Підстава неконкурентної процедури закупівлі. Набір полів у API нестабільний, гарантовано присутній лише code."""

    code: str
    scheme: str | None = None
    title: str | None = None


class TenderValue(_ApiModel):
    """Вартість процедури в тому вигляді, як опублікована; парсер не перераховує її в суму без ПДВ."""

    amount: RawAmount | None = None
    currency: str | None = None
    vat_included: bool | None = Field(
        default=None, validation_alias=AliasChoices("valueAddedTaxIncluded", "vat_included")
    )


class ProcuringEntity(_ApiModel):
    """Замовник процедури. Код ЄДРПОУ зберігається рядком, щоб не втратити провідний нуль."""

    identifier_id: str | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("identifier", "id"), "identifier_id")
    )
    scheme: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("identifier", "scheme"), "scheme"))
    region: str | None = Field(default=None, validation_alias=AliasChoices(AliasPath("address", "region"), "region"))
    kind: str | None = None
    # Легальна назва замовника, прямий ключ верхнього рівня - НЕ contactPoint.name (те - ПІБ фізособи-контакту)
    name: str | None = Field(default=None)


class Lot(_ApiModel):
    """Лот багатолотової процедури. Якщо процедура має лоти, її вартість визначається на рівні лота."""

    id: str | None = None
    status: str | None = None
    value_amount: RawAmount | None = Field(
        default=None, validation_alias=AliasChoices(AliasPath("value", "amount"), "value_amount")
    )


class TenderRaw(_ApiModel):
    """Сира відповідь GET /tenders/{id} - лише тіло data, без обгортки верхнього рівня."""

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
    # На фікстурах date фактично дорівнює dateModified (курсор стрічки подій), а не даті створення.
    # Яка з трьох дат вважається канонічною - вирішує VER-1, не цей парсер.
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
    # Поля cause і causeDescription застаріли й не читаються. Якщо causeDetails відсутній,
    # підстава неконкурентної процедури вважається невідомою, а не помилкою.
    cause_details: CauseDetails | None = Field(
        default=None, validation_alias=AliasChoices("causeDetails", "cause_details")
    )
    lots: list[Lot] = Field(default_factory=list)
