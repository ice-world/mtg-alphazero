# 长训后的关键决策复盘

74 对完整配对中旧权重独赢 10 对，新权重独赢 6 对，其余 58 对胜负相同。10 对败局有不同的分歧来源。统计上无法确认稳定退步，工程上已经能指出具体的策略变化与表示局限。

## 一次只改一个目标的复演

选第 55 号起手（种子 1149150374）。两次均使用新权重、原座位与原对手。控制局逐行重现原新权重对局，对比时只剔除了实际耗时一行。干预局与控制局在付费前的公开战场快照相同，且目标变化前的 985 条真实事件逐字相同。只在全桌第 30 回合将已经决定施放的 Putrefy 从 Sporemound 改指经引擎核验合法的 Atarka，并让双方照常支付费用和响应。

原评估中旧权重成功消灭 Atarka 并获胜；新权重消灭 Sporemound，随后被 Atarka 两次各打 11 点。干预局中龙族响应 Blossoming Defense，Atarka 获得辟邪，Putrefy 结算失败。精灵座位仍然输给龙族。原目标与改目标两局分别在全桌第 34、35 回合结束。复制旧局的目标选择没有复制旧局的胜利。这个事后复演只回答这一个起手的问题，两局均不计入评估胜率。

[控制局实际记录](putrefy-witness/original-target/forge.log) · [干预局实际记录](putrefy-witness/atarka/forge.log)（第 1062–1066 行）

## 统计判断

完整配对中新策略 11/74，旧策略 15/74，差值 -5.4 个百分点。双侧精确 McNemar 检验 p = 0.454。完整配对按牌表分层重采样 20,000 次、保留各牌表的实际完整对数，95% 百分位区间为 [-16.2, +5.4] 个百分点。预定 80 对中有 6 对不完整。原协议按全部 80 对给出的同批胜率差可能范围为 [−12.5, +2.5] 个百分点。

训练的 142 对完整终局中，39 对胜负不同。48 个参数扰动方向里有 25 个净胜差为零。其余方向的得分也仅来自最多三对起手。更新知道整局是否赢下，无法仅从这一个标签定位某次抓牌、选地或去除的价值。没有独立的训练牌表分布前后测，因而无法据此判为过拟合。

## 同一动作菜单上的权重变化

分别固定完整配对中旧轨迹和新轨迹记录的所有优先权菜单，对每一个菜单用两套权重重算 softmax。两列的输入、动作顺序和偏置相同，数值是逐菜单等权平均。搜索可覆盖采样动作。抓牌只指显式带有 draw 特征的候选，不能覆盖所有产生手牌优势的动作。

| 菜单取自 | 类别 | 菜单数 | 用旧权重 | 用新权重 |
|---|---|---:|---:|---:|
| 旧轨迹 | 交给 Forge | 2133 | 30.96% | 38.06% |
| 旧轨迹 | 显式让过 | 2133 | 0.42% | 0.56% |
| 旧轨迹 | 选择带抓牌特征的动作 | 104 | 22.03% | 15.14% |
| 新轨迹 | 交给 Forge | 2199 | 33.26% | 40.49% |
| 新轨迹 | 显式让过 | 2199 | 0.45% | 0.59% |
| 新轨迹 | 选择带抓牌特征的动作 | 126 | 28.47% | 19.82% |

搜索后的实际显式委托次数为旧 576/2133、新 856/2199，显式让过为旧 10/2133、新 7/2199。委托给 Forge 后也可能让过；两个版本走过的局面不同，因此实际比例只作行为描述。

两条轨迹中，分别有 587 和 610 个菜单包含至少两个可选的下地动作。在这些菜单内，同一菜单所有下地选项的 25 维特征和偏置完全相同。即使换权重，基础策略也只能改变下地相对其他行动的概率，无法调整这些地彼此的相对概率。例如第 39 号起手确实在 Forest 与 Golgari Guildgate 间出现了实际落地差异。Forge 与 MCTS 仍可利用具体牌面作选择。

## 逐局记录

T 是 Forge 对整桌计数的回合序号。先对齐四家起手，再依次对照真实游戏事件。比较文本时略去卡牌实例编号，另行核查多生物列举顺序。表中区别早期可见分歧与后来的关键结果。每个编号下面列出选取的实际日志行，卡牌实例编号保留。基础采样记录只有特征、位置与概率，缺少逐决定的最终搜索选项标识。

### 10 对仅旧权重获胜

| 编号 · 牌表 | 早期可见分歧 | 后续核查 |
|---|---|---|
| 18 · ReapTheTides | T15，旧让 Rite of Flame 结算，用 Arcane Denial 反击之后的 Hedron Archive；新当即反击 Rite of Flame。 | 同一张反击咒语用了两个不同窗口。新分支中本回合没有秘石档案上堆叠的记录。 |
| 21 · ReapTheTides | T28，双方都已施放 Seer's Sundial。旧先下 Island，施放 Explore，再下并牺牲 Evolving Wilds；新先施放 Retreat to Kazandu，再下 Island。 | 旧在该回合多了一次下地机会。两边同回合都用 Aesi 攻击了同一位对手。 |
| 39 · ElvenEmpire | T3，旧首地 Forest，新首地横置的 Golgari Guildgate。 | 双方 T7 都施放 Arcane Signet，T15 都施放 Lathril。未见首地差异延误指挥官；到 T23 旧出 Moldervine Reclamation，新重施 Lathril。 |
| 46 · SneakAttack | T16，旧在自己的维持阶段施放 Notion Thief，新在抓牌阶段施放，均成功结算。 | 更大的场面差在 T43：旧把 Blackblade Reforged 装给 Maja，打出 13 点；新分支 Maja 打出 2 点，T46 新把剑装给人类战士衍生物，后者也打出 14 点。 |
| 48 · ElvenEmpire | T2，旧先下 Swamp，新先下 Path of Ancestry；T6 互换先后。 | 双方 T10 都施放 Farhaven Elf。T18 旧选 Marwyn，新选 Poison-Tip Archer。新最终死于指挥官伤害，首地的代价无法单独确定。 |
| 50 · ReapTheTides | T17，旧先施放 Murkfiend Liege 再下 Forest，新先下 Forest 再施放 Aesi。T21 各自补上另一只生物。 | T25 旧选 Scourge of Fleets，新选 Avenger of Zendikar。这是展开顺序的分歧，不能据一局认定早出 Aesi 更差。 |
| 55 · ElvenEmpire | T18，双方都施放 Elven Ambush，都造两个精灵；旧在维持阶段施放，新在抓牌阶段施放。 | T30 旧用 Putrefy 消灭 Atarka，新消灭 Sporemound。新分支的 Atarka 已于 T29 结算，T32 对被测座位两次各打 11 点，另有其他龙一同造成伤害，该座位生命降至 −11。 |
| 57 · ArmForBattle | T3，旧先下横置的 Wind-Scarred Crag，新先下 Plains；T7 旧已能出 Mask of Avacyn，新才下横置地。 | 新到 T11 才出面具。两边还把 Swords to Plowshares 用给不同目标，旧解 Warden of Evos Isle，新解 Gisa and Geralf。 |
| 61 · ElvenEmpire | T28 第一处文本差只是两名攻击者的列举顺序。双方实际阻挡相同，精灵座位生命都从 22 到 15。 | T33 旧使用 Lathril 的异能，让三位对手各失去 10 点生命，T36 又启动一次。新在 T33 施放 Casualties of War 等牌，这一整局没有 Lathril 的主动异能结算记录。 |
| 75 · SneakAttack | T20 首先可见的实质分歧来自对手。新分支里 Grave Danger 用 Feed the Swarm 消灭 Ogre Slumlord，旧分支直接进入结束阶段。 | T23 旧能用 Ogre Slumlord 和 Anowon 一起攻击 Godo，新仅用 Anowon。额外的攻击者在新分支已被去除，这次攻击无法用于指认模型漏攻。 |

**18 · 种子 1166063988**

旧 · [worker-2 日志](evaluation/worker-2/forge.log)

- L11456 · T15 · Add To Stack: Heur(4)-GodoHelm cast Rite of Flame
- L11463 · T15 · Add To Stack: Heur(3)-ReapTheTides cast Arcane Denial targeting [Hedron Archive]
- L11465 · T15 · Resolve Stack: Arcane Denial (204) - Counter Hedron Archive (326). Draw a card. Draw up to two cards.

新 · [worker-2 日志](evaluation/worker-2/forge.log)

- L14279 · T15 · Add To Stack: Heur(4)-GodoHelm cast Rite of Flame
- L14282 · T15 · Add To Stack: Heur(3)-ReapTheTides cast Arcane Denial targeting [Add {R}{R}, then add {R} for each card named Rite of Flame in each graveyard. ]
- L14284 · T15 · Resolve Stack: Arcane Denial (204) - Counter Rite of Flame (382). Draw a card. Draw up to two cards.


**21 · 种子 1112516286**

旧 · [worker-1 日志](evaluation/worker-1/forge.log)

- L15014 · T28 · Add To Stack: Heur(4)-ReapTheTides cast Seer's Sundial
- L15016 · T28 · Land: Heur(4)-ReapTheTides played Island (354)
- L15025 · T28 · Add To Stack: Heur(4)-ReapTheTides cast Explore
- L15027 · T28 · Land: Heur(4)-ReapTheTides played Evolving Wilds (317)
- L15033 · T28 · Add To Stack: Heur(4)-ReapTheTides activated Evolving Wilds
- L15041 · T28 · Combat: Heur(4)-ReapTheTides assigned Aesi, Tyrant of Gyre Strait (403) to attack Heur(3)-GraveDanger.

新 · [worker-1 日志](evaluation/worker-1/forge.log)

- L13389 · T28 · Add To Stack: Heur(4)-ReapTheTides cast Seer's Sundial
- L13394 · T28 · Add To Stack: Heur(4)-ReapTheTides cast Retreat to Kazandu
- L13396 · T28 · Land: Heur(4)-ReapTheTides played Island (340)
- L13405 · T28 · Combat: Heur(4)-ReapTheTides assigned Aesi, Tyrant of Gyre Strait (403) to attack Heur(3)-GraveDanger.


**39 · 种子 1113914365**

旧 · [worker-3 日志](evaluation/worker-3/forge.log)

- L23756 · T3 · Land: Heur(2)-ElvenEmpire played Forest (132)
- L23832 · T7 · Add To Stack: Heur(2)-ElvenEmpire cast Arcane Signet
- L24018 · T15 · Add To Stack: Heur(2)-ElvenEmpire cast Lathril, Blade of the Elves
- L24240 · T23 · Add To Stack: Heur(2)-ElvenEmpire cast Moldervine Reclamation

新 · [worker-3 日志](evaluation/worker-3/forge.log)

- L25251 · T3 · Replacement Effect: Golgari Guildgate enters tapped.
- L25252 · T3 · Land: Heur(2)-ElvenEmpire played Golgari Guildgate (143)
- L25328 · T7 · Add To Stack: Heur(2)-ElvenEmpire cast Arcane Signet
- L25513 · T15 · Add To Stack: Heur(2)-ElvenEmpire cast Lathril, Blade of the Elves
- L25735 · T23 · Add To Stack: Heur(2)-ElvenEmpire cast Lathril, Blade of the Elves


**46 · 种子 1149016055**

旧 · [worker-2 日志](evaluation/worker-2/forge.log)

- L32680 · T16 · Phase: Heur(1)-SneakAttack's Upkeep step
- L32685 · T16 · Add To Stack: Heur(1)-SneakAttack cast Notion Thief
- L33616 · T43 · Add To Stack: Heur(1)-SneakAttack activated Blackblade Reforged targeting [Maja, Bretagard Protector (359)]
- L33625 · T43 · Damage: Maja, Bretagard Protector (359) deals 13 combat damage to Heur(2)-ChaosIncarnate.

新 · [worker-2 日志](evaluation/worker-2/forge.log)

- L30631 · T16 · Phase: Heur(1)-SneakAttack's Draw step
- L30636 · T16 · Add To Stack: Heur(1)-SneakAttack cast Notion Thief
- L31575 · T43 · Damage: Maja, Bretagard Protector (359) deals 2 combat damage to Heur(2)-ChaosIncarnate.
- L31676 · T46 · Add To Stack: Heur(1)-SneakAttack activated Blackblade Reforged targeting [Human Warrior Token (1037)]
- L31692 · T46 · Damage: Human Warrior Token (1037) deals 14 combat damage to Heur(4)-TokenTriumph.


**48 · 种子 1123528951**

旧 · [worker-0 日志](evaluation/worker-0/forge.log)

- L32680 · T2 · Land: Heur(1)-ElvenEmpire played Swamp (90)
- L32821 · T10 · Add To Stack: Heur(1)-ElvenEmpire cast Farhaven Elf
- L33014 · T18 · Add To Stack: Heur(1)-ElvenEmpire cast Marwyn, the Nurturer

新 · [worker-0 日志](evaluation/worker-0/forge.log)

- L34060 · T2 · Replacement Effect: Path of Ancestry enters tapped.
- L34204 · T10 · Add To Stack: Heur(1)-ElvenEmpire cast Farhaven Elf
- L34397 · T18 · Add To Stack: Heur(1)-ElvenEmpire cast Poison-Tip Archer
- L35344 · T38 · Game Outcome: Heur(1)-ElvenEmpire has lost due to accumulation of 21 damage from generals


**50 · 种子 1175990654**

旧 · [worker-2 日志](evaluation/worker-2/forge.log)

- L34577 · T17 · Add To Stack: Heur(3)-ReapTheTides cast Murkfiend Liege
- L34579 · T17 · Land: Heur(3)-ReapTheTides played Forest (220)
- L34718 · T21 · Add To Stack: Heur(3)-ReapTheTides cast Aesi, Tyrant of Gyre Strait
- L34842 · T25 · Add To Stack: Heur(3)-ReapTheTides cast Scourge of Fleets

新 · [worker-2 日志](evaluation/worker-2/forge.log)

- L36811 · T17 · Land: Heur(3)-ReapTheTides played Forest (220)
- L36818 · T17 · Add To Stack: Heur(3)-ReapTheTides cast Aesi, Tyrant of Gyre Strait
- L36944 · T21 · Add To Stack: Heur(3)-ReapTheTides cast Murkfiend Liege
- L37065 · T25 · Add To Stack: Heur(3)-ReapTheTides cast Avenger of Zendikar


**55 · 种子 1149150374**

旧 · [worker-3 日志](evaluation/worker-3/forge.log)

- L37273 · T18 · Add To Stack: Heur(2)-ElvenEmpire cast Elven Ambush
- L37274 · T18 · Resolve Stack: Elven Ambush (116) - Heur(2)-ElvenEmpire creates two 1/1 green Elf Warrior creature tokens.
- L37791 · T29 · Resolve Stack: Atarka, World Render - Creature 6 / 4
- L37816 · T30 · Add To Stack: Heur(2)-ElvenEmpire cast Putrefy targeting [Atarka, World Render (100)]
- L37818 · T30 · Resolve Stack: Putrefy (167) - Destroy Atarka, World Render (100). It can't be regenerated.

新 · [worker-3 日志](evaluation/worker-3/forge.log)

- L35947 · T18 · Add To Stack: Heur(2)-ElvenEmpire cast Elven Ambush
- L35948 · T18 · Resolve Stack: Elven Ambush (116) - Heur(2)-ElvenEmpire creates two 1/1 green Elf Warrior creature tokens.
- L36449 · T29 · Resolve Stack: Atarka, World Render - Creature 6 / 4
- L36496 · T30 · Add To Stack: Heur(2)-ElvenEmpire cast Putrefy targeting [Sporemound (391)]
- L36624 · T32 · Damage: Atarka, World Render (100) deals 11 combat damage to Heur(2)-ElvenEmpire.
- L36633 · T32 · Damage: Atarka, World Render (100) deals 11 combat damage to Heur(2)-ElvenEmpire.
- L36636 · T32 · Life: Life: Heur(2)-ElvenEmpire 9 > -11


**57 · 种子 1158694180**

旧 · [worker-1 日志](evaluation/worker-1/forge.log)

- L41311 · T3 · Replacement Effect: Wind-Scarred Crag enters tapped.
- L41385 · T7 · Add To Stack: Heur(2)-ArmForBattle cast Mask of Avacyn
- L41460 · T11 · Add To Stack: Heur(2)-ArmForBattle cast Swords to Plowshares targeting [Warden of Evos Isle (97)]

新 · [worker-1 日志](evaluation/worker-1/forge.log)

- L40052 · T3 · Land: Heur(2)-ArmForBattle played Plains (165)
- L40120 · T7 · Land: Heur(2)-ArmForBattle played Wind-Scarred Crag (198)
- L40170 · T9 · Add To Stack: Heur(2)-ArmForBattle cast Swords to Plowshares targeting [Gisa and Geralf (403)]
- L40205 · T11 · Add To Stack: Heur(2)-ArmForBattle cast Mask of Avacyn


**61 · 种子 1171215545**

旧 · [worker-1 日志](evaluation/worker-1/forge.log)

- L45205 · T28 · Combat: Heur(3)-ChaosIncarnate assigned Lotleth Giant (994) and Ruthless Winnower (995) to attack Heur(4)-ElvenEmpire.
- L45207 · T28 · Combat: Heur(4)-ElvenEmpire didn't block Lotleth Giant (994).
- L45208 · T28 · Heur(4)-ElvenEmpire assigned Ruthless Winnower (374) to block Ruthless Winnower (995).
- L45214 · T28 · Life: Life: Heur(4)-ElvenEmpire 22 > 15
- L45451 · T33 · Add To Stack: Heur(4)-ElvenEmpire activated Lathril, Blade of the Elves
- L45456 · T33 · Resolve Stack: Lathril, Blade of the Elves (403) - Heur(1)-TokenTriumph, Heur(2)-GraveDanger and Heur(3)-ChaosIncarnate each lose 10 life. Heur(4)-ElvenEmpire gains 10 life.
- L45545 · T36 · Add To Stack: Heur(4)-ElvenEmpire activated Lathril, Blade of the Elves
- L45549 · T36 · Resolve Stack: Lathril, Blade of the Elves (403) - Heur(1)-TokenTriumph and Heur(2)-GraveDanger each lose 10 life. Heur(4)-ElvenEmpire gains 10 life.

新 · [worker-1 日志](evaluation/worker-1/forge.log)

- L43448 · T28 · Combat: Heur(3)-ChaosIncarnate assigned Ruthless Winnower (995) and Lotleth Giant (994) to attack Heur(4)-ElvenEmpire.
- L43450 · T28 · Combat: Heur(4)-ElvenEmpire assigned Ruthless Winnower (374) to block Ruthless Winnower (995).
- L43451 · T28 · Heur(4)-ElvenEmpire didn't block Lotleth Giant (994).
- L43457 · T28 · Life: Life: Heur(4)-ElvenEmpire 22 > 15
- L43681 · T33 · Add To Stack: Heur(4)-ElvenEmpire cast Casualties of War
- L43718 · T33 · Add To Stack: Heur(4)-ElvenEmpire cast Nullmage Shepherd
- L43723 · T33 · Add To Stack: Heur(4)-ElvenEmpire cast Sylvan Messenger


**75 · 种子 1161864236**

旧 · [worker-3 日志](evaluation/worker-3/forge.log)

- L49811 · T20 · Phase: Heur(1)-GraveDanger's End step
- L49894 · T23 · Combat: Heur(4)-SneakAttack assigned Ogre Slumlord (362) and Anowon, the Ruin Thief (403) to attack Heur(3)-GodoHelm.

新 · [worker-3 日志](evaluation/worker-3/forge.log)

- L51277 · T20 · Add To Stack: Heur(1)-GraveDanger cast Feed the Swarm targeting [Ogre Slumlord (362)]
- L51278 · T20 · Zone Change: Ogre Slumlord (362) was put into Graveyard from Battlefield.
- L51428 · T23 · Combat: Heur(4)-SneakAttack assigned Anowon, the Ruin Thief (403) to attack Heur(3)-GodoHelm.


### 6 对仅新权重获胜

| 编号 · 牌表 | 早期可见分歧 | 后续核查 |
|---|---|---|
| 5 · ReapTheTides | T7，旧下 Forest，新下 Island。 | 两边接着都施放 Rampant Growth。这里也是换首个可见的地牌选择，却由新权重获胜。 |
| 7 · ElvenEmpire | T12，旧下 Swamp，新下 Forest。 | T16 双方补另一种地，都在当回合施放 Lathril。 |
| 31 · ReapTheTides | T20，对手用 Dragonkin Berserker 进攻。旧分支攻击 Chaos Incarnate，新分支攻击 Godo。 | 被测座位到 T26 才出现这里列出的施法差异，旧出 Aesi，新出 Simic Charm 和 Sharktocrab。 |
| 33 · SneakAttack | T31，同一只 Josu Vess 进攻。旧没有阻挡，受 5 点伤害；新用三个生物合挡。 | 新分支保住这 5 点生命并杀死 Josu Vess，代价是 Anowon 和 Frogtosser Banneret 也进坟场。 |
| 42 · ElvenEmpire | T20，支付法术力即开始不同。旧出 Bounty of Skemfar，新出 Dwynen, Gilt-Leaf Daen。 | 同一个战前主阶段，新分支优先展开生物并最终赢下本局。 |
| 53 · ReapTheTides | T11，旧下 Forest，新下横置的 Simic Growth Chamber。 | 旧当回合施放 Simic Charm，新在 T15 施放 Wickerbough Elder。先下横置地在这个起手也能获胜。 |

**5 · 种子 1130854584**

旧 · [worker-1 日志](evaluation/worker-1/forge.log)

- L2071 · T7 · Land: Heur(4)-ReapTheTides played Forest (324)
- L2074 · T7 · Add To Stack: Heur(4)-ReapTheTides cast Rampant Growth

新 · [worker-1 日志](evaluation/worker-1/forge.log)

- L3260 · T7 · Land: Heur(4)-ReapTheTides played Island (350)
- L3263 · T7 · Add To Stack: Heur(4)-ReapTheTides cast Rampant Growth


**7 · 种子 1163671124**

旧 · [worker-3 日志](evaluation/worker-3/forge.log)

- L2203 · T12 · Land: Heur(2)-ElvenEmpire played Swamp (191)
- L2286 · T16 · Land: Heur(2)-ElvenEmpire played Forest (129)
- L2291 · T16 · Add To Stack: Heur(2)-ElvenEmpire cast Lathril, Blade of the Elves

新 · [worker-3 日志](evaluation/worker-3/forge.log)

- L3209 · T12 · Land: Heur(2)-ElvenEmpire played Forest (129)
- L3292 · T16 · Land: Heur(2)-ElvenEmpire played Swamp (191)
- L3297 · T16 · Add To Stack: Heur(2)-ElvenEmpire cast Lathril, Blade of the Elves


**31 · 种子 1140072291**

旧 · [worker-3 日志](evaluation/worker-3/forge.log)

- L20473 · T20 · Combat: Heur(4)-DraconicDestruction assigned Dragonkin Berserker (321) to attack Heur(3)-ChaosIncarnate.
- L20622 · T26 · Add To Stack: Heur(2)-ReapTheTides cast Aesi, Tyrant of Gyre Strait

新 · [worker-3 日志](evaluation/worker-3/forge.log)

- L18574 · T20 · Combat: Heur(4)-DraconicDestruction assigned Dragonkin Berserker (321) to attack Heur(1)-GodoHelm.
- L18718 · T26 · Add To Stack: Heur(2)-ReapTheTides cast Simic Charm
- L18725 · T26 · Add To Stack: Heur(2)-ReapTheTides cast Sharktocrab


**33 · 种子 1115313531**

旧 · [worker-1 日志](evaluation/worker-1/forge.log)

- L23978 · T31 · Combat: Heur(1)-GraveDanger assigned Josu Vess, Lich Knight (40) to attack Heur(2)-SneakAttack.
- L23980 · T31 · Combat: Heur(2)-SneakAttack didn't block Josu Vess, Lich Knight (40).
- L23983 · T31 · Damage: Josu Vess, Lich Knight (40) deals 5 combat damage to Heur(2)-SneakAttack.
- L23984 · T31 · Life: Life: Heur(2)-SneakAttack 19 > 14

新 · [worker-1 日志](evaluation/worker-1/forge.log)

- L25426 · T31 · Combat: Heur(1)-GraveDanger assigned Josu Vess, Lich Knight (40) to attack Heur(2)-SneakAttack.
- L25428 · T31 · Combat: Heur(2)-SneakAttack assigned Zombie Token (431), Frogtosser Banneret (123) and Anowon, the Ruin Thief (201) to block Josu Vess, Lich Knight (40).
- L25436 · T31 · Zone Change: Josu Vess, Lich Knight (40) was put into Graveyard from Battlefield.
- L25437 · T31 · Zone Change: Anowon, the Ruin Thief (201) was put into Graveyard from Battlefield.
- L25438 · T31 · Zone Change: Frogtosser Banneret (123) was put into Graveyard from Battlefield.


**42 · 种子 1111126383**

旧 · [worker-2 日志](evaluation/worker-2/forge.log)

- L29056 · T20 · Phase: Heur(3)-ElvenEmpire's Main phase, precombat
- L29058 · T20 · Mana: Swamp (292) - {T}: Add {B}.
- L29060 · T20 · Add To Stack: Heur(3)-ElvenEmpire cast Bounty of Skemfar

新 · [worker-2 日志](evaluation/worker-2/forge.log)

- L27729 · T20 · Phase: Heur(3)-ElvenEmpire's Main phase, precombat
- L27731 · T20 · Mana: Foul Orchard (242) - {T}: Add {B} or {G}.
- L27734 · T20 · Add To Stack: Heur(3)-ElvenEmpire cast Dwynen, Gilt-Leaf Daen


**53 · 种子 1178444127**

旧 · [worker-1 日志](evaluation/worker-1/forge.log)

- L38578 · T11 · Land: Heur(4)-ReapTheTides played Forest (324)
- L38588 · T11 · Add To Stack: Heur(4)-ReapTheTides cast Simic Charm
- L38664 · T15 · Land: Heur(4)-ReapTheTides played Simic Growth Chamber (378)

新 · [worker-1 日志](evaluation/worker-1/forge.log)

- L36645 · T11 · Replacement Effect: Simic Growth Chamber enters tapped.
- L36646 · T11 · Land: Heur(4)-ReapTheTides played Simic Growth Chamber (378)
- L36733 · T15 · Add To Stack: Heur(4)-ReapTheTides cast Wickerbough Elder


## 判断与下一项可检验的假设

这 74 对不足以确认真实胜率下降。相同菜单复算支持委托偏好上升和显式抓牌偏好下降；日志与代码共同证实地牌排序的信息缺失。这些都是可测的机制，尚无证据把净少赢的四场归因于其中任何一个。若要区分过拟合与训练信号噪声，优先冻结现有两套权重，在新开发种子上同时做六副训练牌与未训练牌表的配对测评。若进一步检验下地表示，再做只增加颜色需求和横置进场信息的独立消融。已复盘的 16 对只用于诊断。
