Group ownership and funding
===========================

Use :func:`lconrg.settle_group_funding` with a :class:`lconrg.GroupOwnership`
declaration, opening accounts, facilities and settled instructions. The
result records cash by legal entity, account and native currency,
principal by facility, and all cash legs grouped by the instruction that
produced them. The separate :func:`lconrg.calculate_portfolio` continues to
run independent cases.

Ownership
---------

A :class:`lconrg.GroupEntity` identifies a company, holding company or joint
venture and its functional currency. Entity IDs come from the caller.
A direct :class:`lconrg.OwnershipInterest` uses an exact positive
``fractions.Fraction`` and civil dates. An interest takes effect on its
start date and ends immediately before its optional end date. Query
``interests_at(date)`` to see the relationships active on a given date.
The graph rejects unknown parties, self-ownership, overlapping records
for the same pair, total direct ownership above 100%, circular ownership
and conflicting sole control. It checks the whole declared history,
including dates with no funding events. Residual economic interests belong
outside the declared entities.

An interest records sole control, joint control or no control explicitly.
A 60% economic interest can have joint control, and a minority holder can
have sole control under supplied terms. Treat the declarations as modelling
inputs. The API resolves direct interests only. Indirect control, ultimate
attribution, contractual rights without a recorded economic interest and
consolidation policy are outside this ledger.

Funding and cash
----------------

* Group debt names the legal borrower and currency. An intercompany
  facility also names its group lender. A draw increases principal and a
  principal repayment reduces it. A supplied interest payment moves cash
  without changing principal. External debt has one cash leg inside the
  model. An intercompany movement has two equal and opposite legs with the
  same transfer ID, native currency and settlement date.
* A dividend instruction specifies the amount paid and the ownership
  record date, which may precede settlement. For an internal payment, the
  receiving entity must be a direct owner on that record date. Use
  ``recipient=None`` for an instructed external cash payment when the payer
  has a residual share outside the model. The ledger uses the supplied
  amount for each payment, with no allocation by ownership percentage.
* A restricted account can receive cash and blocks every debit. An explicit
  reserve deposit moves cash between accounts of the same entity and
  currency. Each debit requires sufficient cash in the particular account.
  Another account's liquidity is unavailable. The same-day event order is
  the caller's settlement order.

Amounts are integer GBP, EUR or USD minor units. Accounts can use a
currency other than the entity's functional currency. Internal settlement
legs use the same account currency and no conversion is applied.
Portfolio translation, eliminations and repatriation belong to
`#184 <https://github.com/rossmoffat/lconrg/issues/184>`_.
The ledger takes actual or instructed principal movements, interest and
dividends. It has no debt sizing, interest accrual, statutory dividend
tests, withholding, reserve releases or lender waterfall.

Worked reference
----------------

Run ``python docs/examples/group/group_funding.py`` against the installed
wheel. The example uses a sterling holding company and a EUR-functional
joint venture with sterling cash accounts. The holding company's
economic share falls from 3/5 to 2/5 on 1 July. Joint control applies
throughout. All amounts below are GBP pence and the tolerance is zero
pence.

.. list-table::
   :header-rows: 1

   * - Settlement
     - Holdco available
     - JV available
     - JV restricted
   * - Opening
     - 100
     - 10
     - 70
   * - 28 June, bank draw of 50
     - 150
     - 10
     - 70
   * - 29 June, intercompany advance of 90
     - 60
     - 100
     - 70
   * - 30 June, intercompany interest of 3
     - 63
     - 97
     - 70
   * - 1 July, principal repayment of 20
     - 83
     - 77
     - 70
   * - 2 July, cash dividend of 12
     - 95
     - 65
     - 70

Total closing cash is 230 = 100 + 10 + 70 + 50. The four intercompany
movements have eight legs, with 125p in total on each side. The bank is
owed 50p and the JV owes the holding company 90 − 20 = 70p. A subsequent
96p advance from the holding company fails with only 95p in its paying
account. The tests also reject paying a 1p dividend directly from the
JV's 70p reserve or assigning that reserve to the holding company's
lender leg.
