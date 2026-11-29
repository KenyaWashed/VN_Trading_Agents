/**
 * MAVE-Q v7 In-Browser VN T+2.5 Bracket Order Backtester (< 50ms)
 * Mirrors `src/vn_rsi/v7_production/paper_broker.py` (`VirtualPaperBroker`) mathematically.
 * Research Topic / Virtual Paper-Trading Prototype (100% Virtual VND — No Financial Advice).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.V7BracketBacktester = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function roundHoseTick(price) {
    var px = Math.max(100.0, Number(price));
    var step = 100.0;
    if (px < 10000.0) step = 10.0;
    else if (px < 50000.0) step = 50.0;
    return Math.round(Math.round(px / step) * step * 100) / 100;
  }

  function oneWayCostBps(side, exchange, notionalVnd, adv20dVnd, rules) {
    var commBps = rules.commBps !== undefined ? Number(rules.commBps) : 15.0;
    var sellTaxBps = rules.sellTaxBps !== undefined ? Number(rules.sellTaxBps) : 10.0;
    var buyTaxBps = rules.buyTaxBps !== undefined ? Number(rules.buyTaxBps) : 0.0;
    var halfSpreads = { HOSE: 12.0, HNX: 25.0, UPCOM: 45.0 };
    var ex = String(exchange || "HOSE").toUpperCase();
    var halfSpread = halfSpreads[ex] !== undefined ? halfSpreads[ex] : 20.0;
    var impactCoeff = rules.impactCoeffBps !== undefined ? Number(rules.impactCoeffBps) : 35.0;
    var safeAdv = Math.max(1e6, Number(adv20dVnd || 1e9));
    var part = Math.min(Math.max(0.0, Number(notionalVnd)) / safeAdv, 1.0);
    var taxBps = side === "sell" ? sellTaxBps : buyTaxBps;
    return commBps + taxBps + halfSpread + impactCoeff * Math.sqrt(part);
  }

  function roundStdDev(arr) {
    if (arr.length < 2) return 0.0;
    var sum = 0.0;
    for (var i = 0; i < arr.length; i++) sum += arr[i];
    var mean = sum / arr.length;
    var sq = 0.0;
    for (var j = 0; j < arr.length; j++) {
      var d = arr[j] - mean;
      sq += d * d;
    }
    return Math.sqrt(sq / (arr.length - 1));
  }

  /**
   * Exact single- or multi-symbol ticket replay over bar snapshots (Parity-tested with VirtualPaperBroker).
   * @param {Array<Object>} tradingDays - Array of { date, barsBySymbol: { [sym]: DayBar }, pendingTickets: Array }
   * @param {Object} opts - { initialCapitalVnd, maxPositions, minHoldBars, commBps, sellTaxBps, enforceT25 }
   */
  function simulateTicketsSeries(tradingDays, opts) {
    opts = opts || {};
    var initialCap = Number(opts.initialCapitalVnd || 1000000000.0);
    var maxPositions = Math.max(1, Number(opts.maxPositions || 6));
    var intradaySameDay = Boolean(opts.intradaySameDay);
    var enforceT25 = intradaySameDay ? false : (opts.enforceT25 !== undefined ? Boolean(opts.enforceT25) : true);
    var minHoldBars = enforceT25 ? Number(opts.minHoldBars !== undefined ? opts.minHoldBars : 3) : 1;
    var maxAdvPart = Number(opts.maxAdvParticipation !== undefined ? opts.maxAdvParticipation : 0.05);
    var rules = {
      commBps: opts.commBps !== undefined ? Number(opts.commBps) : 15.0,
      sellTaxBps: opts.sellTaxBps !== undefined ? Number(opts.sellTaxBps) : 10.0,
      buyTaxBps: 0.0,
      impactCoeffBps: opts.impactCoeffBps !== undefined ? Number(opts.impactCoeffBps) : 35.0
    };

    var cashVnd = initialCap;
    var realizedPnlVnd = 0.0;
    var peakNavVnd = initialCap;
    var maxDrawdown = 0.0;
    var positions = {}; // sym -> position obj
    var equityCurve = [];
    var tradeLog = [];
    var lossDayStreak = 0;
    var cooldownSessionsLeft = 0;
    var riskPctPerTrade = opts.riskPctPerTrade !== undefined ? Number(opts.riskPctPerTrade) : 0.0320;
    var eventCounts = {
      BUY_FILLED: 0,
      CANCELLED_FOMO_GAP: 0,
      CANCELLED_CEILING_LOCK: 0,
      CANCELLED_OUT_OF_ZONE: 0,
      GATE_REJECTED: 0,
      COOL_DOWN_SKIP: 0,
      TP1_PARTIAL: 0,
      TP2_PARTIAL: 0,
      TP2_FULL: 0,
      TP3_FULL: 0,
      BREAKEVEN_STOP: 0,
      PROFIT_LOCK_STOP: 0,
      EOD_SAME_DAY_CLOSE: 0,
      TRAILING_STOP: 0,
      SL_INTRADAY: 0,
      SL_HARD: 0,
      SL_GAP_DOWN: 0,
      LOCKED_T25: 0,
      FLOOR_TRAPPED: 0
    };

    function computeVnRiskShares(equityVnd, riskPct, entryPrice, stopLossPrice) {
      var riskBudget = Math.max(0.0, Number(equityVnd) * Number(riskPct));
      var priceRisk = Math.max(50.0, Number(entryPrice) - Number(stopLossPrice));
      var feePerShare = Number(entryPrice) * 0.0055;
      var unitLoss = priceRisk + feePerShare;
      var rawShares = Math.floor(riskBudget / Math.max(50.0, unitLoss));
      return Math.max(100, Math.floor(rawShares / 100) * 100);
    }

    function currentNav(barsToday) {
      var eq = 0.0;
      var syms = Object.keys(positions);
      for (var i = 0; i < syms.length; i++) {
        var sym = syms[i];
        var pos = positions[sym];
        var totSh = 0;
        var sumCost = 0.0;
        for (var k = 0; k < pos.lots.length; k++) {
          totSh += pos.lots[k].shares;
          sumCost += pos.lots[k].shares * pos.lots[k].entryPrice;
        }
        var avgE = totSh > 0 ? sumCost / totSh : 0.0;
        var px = barsToday[sym] ? barsToday[sym].close : avgE;
        eq += totSh * px;
      }
      return cashVnd + eq;
    }

    function sellAvailable(pos, sharesToSell, execPrice, barDate, bar, reason) {
      if (sharesToSell <= 0) return 0.0;
      var sold = 0;
      var costBasisSold = 0.0;
      var newLots = [];
      for (var i = 0; i < pos.lots.length; i++) {
        var lot = pos.lots[i];
        if (lot.status === "AVAILABLE_T25" && sold < sharesToSell) {
          var take = Math.min(lot.shares, sharesToSell - sold);
          sold += take;
          costBasisSold += take * lot.entryPrice;
          var rem = lot.shares - take;
          if (rem > 0) {
            lot.shares = rem;
            newLots.push(lot);
          }
        } else {
          newLots.push(lot);
        }
      }
      pos.lots = newLots;
      if (sold <= 0) return 0.0;

      var grossProceeds = sold * execPrice;
      var cBps = oneWayCostBps("sell", bar.exchange || "HOSE", grossProceeds, bar.adv20d || 1e9, rules);
      var feeVnd = grossProceeds * (cBps / 10000.0);
      var netProceeds = grossProceeds - feeVnd;
      var pnlVnd = netProceeds - costBasisSold;

      cashVnd += netProceeds;
      realizedPnlVnd += pnlVnd;
      eventCounts[reason] = (eventCounts[reason] || 0) + 1;
      tradeLog.push({
        date: barDate,
        symbol: pos.symbol,
        side: "SELL",
        reason: reason,
        shares: sold,
        price: Math.round(execPrice * 100) / 100,
        feeVnd: Math.round(feeVnd),
        pnlVnd: Math.round(pnlVnd),
        pnlPct: Math.round((pnlVnd / Math.max(1.0, costBasisSold)) * 10000) / 10000
      });
      return pnlVnd;
    }

    for (var dayIdx = 0; dayIdx < tradingDays.length; dayIdx++) {
      var day = tradingDays[dayIdx];
      var dStr = String(day.date);
      var barsToday = day.barsBySymbol || {};
      var pending = day.pendingTickets || [];

      if (intradaySameDay) {
        // v7.2 Same-Day Intraday Lifecycle (`Open -> TP1(1R)/TP2(2R)/TP3(3R)/SL -> EOD ATC Close`)
        var navStart = currentNav(barsToday);
        var dailyPnl = 0.0;
        var carrySyms = Object.keys(positions);
        for (var cIdx = 0; cIdx < carrySyms.length; cIdx++) {
          var cSym = carrySyms[cIdx];
          var cPos = positions[cSym];
          var cBar = barsToday[cSym];
          if (!cBar || cBar.isHalted) continue;
          var cFlrLock = Boolean(cBar.hitFloor) || (cBar.open <= cBar.floor * 1.001 && cBar.close <= cBar.floor * 1.001);
          if (cFlrLock) {
            eventCounts.FLOOR_TRAPPED += 1;
            continue;
          }
          var cTot = 0;
          for (var cl = 0; cl < cPos.lots.length; cl++) {
            cPos.lots[cl].status = "AVAILABLE_T25";
            cTot += cPos.lots[cl].shares;
          }
          dailyPnl += sellAvailable(cPos, cTot, cBar.open, dStr, cBar, "EOD_SAME_DAY_CLOSE");
          delete positions[cSym];
        }

        var inCooldown = cooldownSessionsLeft > 0;
        if (inCooldown) cooldownSessionsLeft -= 1;

        var todayFilled = 0;
        for (var itIdx = 0; itIdx < pending.length; itIdx++) {
          var itkt = pending[itIdx];
          if (itkt.action !== "BUY_BRACKET") continue;
          if (positions[itkt.symbol]) continue;
          var ib = barsToday[itkt.symbol];
          if (!ib || ib.isHalted) continue;
          if (ib.hitCeiling || ib.open >= ib.ceiling * 0.998) {
            eventCounts.CANCELLED_CEILING_LOCK += 1;
            continue;
          }
          if (ib.open > itkt.entryHigh) {
            eventCounts.CANCELLED_FOMO_GAP += 1;
            continue;
          }
          if (ib.open < itkt.entryLow) {
            eventCounts.CANCELLED_OUT_OF_ZONE += 1;
            continue;
          }
          if (!(ib.low <= itkt.entryHigh && ib.high >= itkt.entryLow)) {
            eventCounts.CANCELLED_OUT_OF_ZONE += 1;
            continue;
          }

          var iRawFill = Math.min(Math.max(ib.open, itkt.entryLow), itkt.entryHigh);
          iRawFill = Math.max(ib.low, Math.min(ib.high, iRawFill));
          var iFillPx = roundHoseTick(iRawFill);

          // 7-Gate Intraday Risk Check (`tradingbot` parity)
          var midE = 0.5 * (itkt.entryLow + itkt.entryHigh);
          var eWidth = midE > 0 ? (itkt.entryHigh - itkt.entryLow) / midE : 999.0;
          var slDistPct = midE > 0 ? (midE - itkt.stopLossPrice) / midE : -1.0;
          var slDistAbs = Math.max(50.0, iFillPx - itkt.stopLossPrice);
          var ceilRoom = ib.ceiling - iFillPx;
          if (inCooldown || lossDayStreak >= 3) {
            eventCounts.COOL_DOWN_SKIP += 1;
            continue;
          }
          if (
            eWidth < 0 || eWidth > 0.0480 ||
            slDistPct < 0.0055 || slDistPct > 0.0550 ||
            itkt.tp1Price <= itkt.entryHigh || itkt.tp1Price > ib.ceiling * 1.0001 ||
            dailyPnl <= -0.025 * (navStart + dailyPnl) ||
            (Object.keys(positions).length + todayFilled >= maxPositions) ||
            ceilRoom < 0.55 * slDistAbs
          ) {
            eventCounts.GATE_REJECTED += 1;
            continue;
          }

          var gateShares = computeVnRiskShares(navStart + dailyPnl, riskPctPerTrade, iFillPx, itkt.stopLossPrice);
          var iSlotsFree = Math.max(1, maxPositions - (Object.keys(positions).length + todayFilled));
          var iBudget = Math.min(cashVnd * 0.985, (navStart / maxPositions) * 1.15);
          iBudget = Math.min(iBudget, (cashVnd / iSlotsFree) * 1.25);
          var iMaxAdv = maxAdvPart * Math.max(ib.adv20d || 1e9, 1e8);
          var riskSizedVnd = gateShares * iFillPx;
          if ((itkt.positionSizeShares || 0) >= 100) {
            riskSizedVnd = Math.min(riskSizedVnd, Number(itkt.positionSizeShares) * iFillPx);
          }
          var iTargetNotional = Math.min(iBudget, iMaxAdv, riskSizedVnd);

          var iEstBps = oneWayCostBps("buy", ib.exchange || "HOSE", iTargetNotional, ib.adv20d || 1e9, rules);
          var iAfford = Math.min(iTargetNotional, cashVnd / (1.0 + iEstBps / 10000.0));
          var iShares = Math.floor(Math.max(0.0, iAfford) / iFillPx / 100) * 100;
          if (iShares < 100) continue;

          var iNotional = iShares * iFillPx;
          var iBuyBps = oneWayCostBps("buy", ib.exchange || "HOSE", iNotional, ib.adv20d || 1e9, rules);
          var iFeeBuy = iNotional * (iBuyBps / 10000.0);
          if (iNotional + iFeeBuy > cashVnd) continue;

          cashVnd -= (iNotional + iFeeBuy);
          dailyPnl -= iFeeBuy;
          todayFilled += 1;
          var tp1 = itkt.tp1Price;
          var tp2 = itkt.tp2Price;
          var tp3 = itkt.tp3Price && itkt.tp3Price > tp2 ? itkt.tp3Price : roundHoseTick(Math.min(ib.ceiling * 0.998, tp2 + Math.max(50.0, tp2 - tp1)));
          var iPos = {
            symbol: itkt.symbol,
            lots: [{ shares: iShares, buyDate: dStr, buyDayIdx: dayIdx, entryPrice: iFillPx, status: "AVAILABLE_T25" }],
            tp1Price: tp1,
            tp2Price: tp2,
            tp3Price: tp3,
            slPrice: itkt.stopLossPrice,
            tp1Hit: false,
            tp2Hit: false
          };
          positions[itkt.symbol] = iPos;
          eventCounts.BUY_FILLED += 1;
          tradeLog.push({
            date: dStr,
            symbol: itkt.symbol,
            side: "BUY",
            reason: "BUY_FILLED",
            shares: iShares,
            price: iFillPx,
            feeVnd: Math.round(iFeeBuy),
            pnlVnd: 0,
            pnlPct: 0.0
          });

          if (Boolean(ib.hitFloor) && ib.close <= ib.floor * 1.001) {
            eventCounts.FLOOR_TRAPPED += 1;
            continue;
          }

          var curSl = iPos.slPrice;
          var dnSwing = Math.max(0.0, iFillPx - ib.low);
          var upSwing = Math.max(0.0, ib.high - iFillPx);
          var slFirst = (ib.low <= curSl) && ((ib.close < iFillPx) || (dnSwing >= upSwing));

          function remShares(p) {
            var s = 0;
            for (var k = 0; k < p.lots.length; k++) s += p.lots[k].shares;
            return s;
          }

          if (slFirst) {
            dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, Math.min(iFillPx, curSl)), dStr, ib, "SL_INTRADAY");
          } else {
            if (ib.high >= tp1 && remShares(iPos) >= 100) {
              var half1 = Math.floor(remShares(iPos) / 2 / 100) * 100;
              var q1 = half1 >= 100 ? half1 : remShares(iPos);
              dailyPnl += sellAvailable(iPos, q1, Math.min(ib.ceiling, Math.max(iFillPx, tp1)), dStr, ib, "TP1_PARTIAL");
              iPos.tp1Hit = true;
              curSl = Math.max(curSl, roundHoseTick(iFillPx * 1.0025));
            }
            if (ib.high >= tp2 && remShares(iPos) >= 100) {
              var half2 = Math.floor(remShares(iPos) / 2 / 100) * 100;
              var q2 = half2 >= 100 ? half2 : remShares(iPos);
              var rTp2 = q2 < remShares(iPos) ? "TP2_PARTIAL" : "TP2_FULL";
              dailyPnl += sellAvailable(iPos, q2, Math.min(ib.ceiling, Math.max(tp1, tp2)), dStr, ib, rTp2);
              iPos.tp2Hit = true;
              curSl = Math.max(curSl, tp1);
            }
            if (ib.high >= tp3 && remShares(iPos) >= 100) {
              dailyPnl += sellAvailable(iPos, remShares(iPos), Math.min(ib.ceiling, Math.max(tp2, tp3)), dStr, ib, "TP3_FULL");
            }
            if (remShares(iPos) >= 100) {
              if (iPos.tp2Hit && ib.close <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, curSl), dStr, ib, "PROFIT_LOCK_STOP");
              } else if (iPos.tp1Hit && ib.close <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, curSl), dStr, ib, "BREAKEVEN_STOP");
              } else if (!iPos.tp1Hit && ib.low <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, Math.min(iFillPx, curSl)), dStr, ib, "SL_INTRADAY");
              } else {
                dailyPnl += sellAvailable(iPos, remShares(iPos), ib.close, dStr, ib, "EOD_SAME_DAY_CLOSE");
              }
            }
          }
          if (remShares(iPos) <= 0) delete positions[itkt.symbol];
        }

        if (todayFilled > 0) {
          if (dailyPnl < 0.0) {
            lossDayStreak += 1;
            if (lossDayStreak >= 3) {
              cooldownSessionsLeft = 1;
              lossDayStreak = 0;
            }
          } else if (dailyPnl > 0.0) {
            lossDayStreak = 0;
          }
        }

        var iEodNav = currentNav(barsToday);
        peakNavVnd = Math.max(peakNavVnd, iEodNav);
        var iDd = (iEodNav - peakNavVnd) / Math.max(1.0, peakNavVnd);
        maxDrawdown = Math.min(maxDrawdown, iDd);
        equityCurve.push({
          date: dStr,
          navVnd: Math.round(iEodNav),
          cashVnd: Math.round(cashVnd),
          drawdown: Math.round(iDd * 100000) / 100000
        });
        continue;
      }

      // 1. Advance T+2.5 settlement stages
      var openSyms = Object.keys(positions);
      for (var s0 = 0; s0 < openSyms.length; s0++) {
        var pos0 = positions[openSyms[s0]];
        for (var l0 = 0; l0 < pos0.lots.length; l0++) {
          var lot0 = pos0.lots[l0];
          var elapsed = dayIdx - lot0.buyDayIdx;
          if (!enforceT25 || elapsed >= minHoldBars) {
            lot0.status = "AVAILABLE_T25";
          } else if (elapsed === 2) {
            lot0.status = "PENDING_T2";
          } else if (elapsed === 1) {
            lot0.status = "PENDING_T1";
          } else {
            lot0.status = "PENDING_T0";
          }
        }
      }

      // 2. Exits
      for (var s1 = 0; s1 < openSyms.length; s1++) {
        var sym = openSyms[s1];
        var pos = positions[sym];
        var bar = barsToday[sym];
        if (!bar || bar.isHalted) continue;

        var avail = 0;
        var totSh = 0;
        var sumCost = 0.0;
        for (var l1 = 0; l1 < pos.lots.length; l1++) {
          totSh += pos.lots[l1].shares;
          sumCost += pos.lots[l1].shares * pos.lots[l1].entryPrice;
          if (pos.lots[l1].status === "AVAILABLE_T25") avail += pos.lots[l1].shares;
        }
        var avgEntry = totSh > 0 ? sumCost / totSh : 0.0;
        var isFloorLocked = Boolean(bar.hitFloor) || (bar.open <= bar.floor * 1.001 && bar.close <= bar.floor * 1.001);
        var slTouched = bar.open <= pos.slPrice || bar.low <= pos.slPrice;

        if (avail < 100) {
          if (slTouched) {
            eventCounts.LOCKED_T25 += 1;
          }
          continue;
        }
        if (isFloorLocked) {
          if (slTouched || pos.tp1Hit) {
            eventCounts.FLOOR_TRAPPED += 1;
          }
          continue;
        }

        if (bar.open <= pos.slPrice) {
          sellAvailable(pos, avail, bar.open, dStr, bar, "SL_GAP_DOWN");
        } else if (bar.low <= pos.slPrice) {
          var slFill = Math.max(bar.floor, Math.min(bar.high, pos.slPrice));
          sellAvailable(pos, avail, slFill, dStr, bar, "SL_HARD");
        } else if (pos.tp1Hit && pos.peakPrice > 0.0 && bar.low <= pos.peakPrice * (1.0 - pos.trailingStopPct)) {
          var trailPx = pos.peakPrice * (1.0 - pos.trailingStopPct);
          var trailFill = Math.max(bar.floor, bar.open < trailPx ? Math.min(bar.open, trailPx) : trailPx);
          sellAvailable(pos, avail, trailFill, dStr, bar, "TRAILING_STOP");
        } else if (bar.high >= pos.tp2Price) {
          var tp2Fill = Math.min(bar.ceiling, Math.max(bar.open, pos.tp2Price));
          sellAvailable(pos, avail, tp2Fill, dStr, bar, "TP2_FULL");
        } else if (!pos.tp1Hit && bar.high >= pos.tp1Price) {
          var halfLots = Math.floor(avail / 2 / 100) * 100;
          var sellQty = halfLots >= 100 ? halfLots : avail;
          var tp1Fill = Math.min(bar.ceiling, Math.max(bar.open, pos.tp1Price));
          sellAvailable(pos, sellQty, tp1Fill, dStr, bar, "TP1_PARTIAL");
          pos.tp1Hit = true;
          pos.slPrice = Math.max(pos.slPrice, roundHoseTick(avgEntry * 1.002));
          pos.peakPrice = Math.max(pos.peakPrice, bar.high);
        }

        var remSh = 0;
        for (var l2 = 0; l2 < pos.lots.length; l2++) remSh += pos.lots[l2].shares;
        if (remSh <= 0) {
          delete positions[sym];
        } else if (pos.tp1Hit) {
          pos.peakPrice = Math.max(pos.peakPrice, bar.high);
        }
      }

      // 3. Entries from t-1 BUY_BRACKET tickets
      for (var tIdx = 0; tIdx < pending.length; tIdx++) {
        var tkt = pending[tIdx];
        if (tkt.action !== "BUY_BRACKET") continue;
        if (Object.keys(positions).length >= maxPositions) break;
        if (positions[tkt.symbol]) continue;
        var b = barsToday[tkt.symbol];
        if (!b || b.isHalted) continue;
        if (b.hitCeiling || b.open >= b.ceiling * 0.998) {
          eventCounts.CANCELLED_CEILING_LOCK += 1;
          continue;
        }
        if (b.open > tkt.entryHigh) {
          eventCounts.CANCELLED_FOMO_GAP += 1;
          continue;
        }
        if (!(b.low <= tkt.entryHigh && b.high >= tkt.entryLow)) {
          eventCounts.CANCELLED_OUT_OF_ZONE += 1;
          continue;
        }

        var rawFill = Math.min(Math.max(b.open, tkt.entryLow), tkt.entryHigh);
        rawFill = Math.max(b.low, Math.min(b.high, rawFill));
        var fillPx = roundHoseTick(rawFill);

        var slotsFree = Math.max(1, maxPositions - Object.keys(positions).length);
        var navNow = currentNav(barsToday);
        var budgetVnd = Math.min(cashVnd * 0.985, (navNow / maxPositions) * 1.05);
        budgetVnd = Math.min(budgetVnd, (cashVnd / slotsFree) * 1.35);
        var maxAdvVnd = maxAdvPart * Math.max(b.adv20d || 1e9, 1e8);
        var targetNotional = Math.min(budgetVnd, maxAdvVnd);
        if ((tkt.positionSizeShares || 0) >= 100) {
          targetNotional = Math.min(targetNotional, Number(tkt.positionSizeShares) * fillPx);
        }

        var estCostBps = oneWayCostBps("buy", b.exchange || "HOSE", targetNotional, b.adv20d || 1e9, rules);
        var affordable = Math.min(targetNotional, cashVnd / (1.0 + estCostBps / 10000.0));
        var shares = Math.floor(Math.max(0.0, affordable) / fillPx / 100) * 100;
        if (shares < 100) continue;

        var notional = shares * fillPx;
        var cBpsBuy = oneWayCostBps("buy", b.exchange || "HOSE", notional, b.adv20d || 1e9, rules);
        var feeBuy = notional * (cBpsBuy / 10000.0);
        var totalDebit = notional + feeBuy;
        if (totalDebit > cashVnd) continue;

        cashVnd -= totalDebit;
        positions[tkt.symbol] = {
          symbol: tkt.symbol,
          lots: [
            {
              shares: shares,
              buyDate: dStr,
              buyDayIdx: dayIdx,
              entryPrice: fillPx,
              status: enforceT25 ? "PENDING_T0" : "AVAILABLE_T25"
            }
          ],
          tp1Price: tkt.tp1Price,
          tp2Price: tkt.tp2Price,
          slPrice: tkt.stopLossPrice,
          trailingStopPct: tkt.trailingStopPct || 0.045,
          tp1Hit: false,
          peakPrice: b.high
        };
        eventCounts.BUY_FILLED += 1;
        tradeLog.push({
          date: dStr,
          symbol: tkt.symbol,
          side: "BUY",
          reason: "BUY_FILLED",
          shares: shares,
          price: fillPx,
          feeVnd: Math.round(feeBuy),
          pnlVnd: 0,
          pnlPct: 0.0
        });
      }

      // 4. Mark-to-market EOD NAV
      var eodNav = currentNav(barsToday);
      peakNavVnd = Math.max(peakNavVnd, eodNav);
      var dd = (eodNav - peakNavVnd) / Math.max(1.0, peakNavVnd);
      maxDrawdown = Math.min(maxDrawdown, dd);
      equityCurve.push({
        date: dStr,
        navVnd: Math.round(eodNav),
        cashVnd: Math.round(cashVnd),
        drawdown: Math.round(dd * 100000) / 100000
      });
    }

    var finalNav = equityCurve.length > 0 ? equityCurve[equityCurve.length - 1].navVnd : cashVnd;
    var rets = [];
    for (var rIdx = 1; rIdx < equityCurve.length; rIdx++) {
      var prevN = Math.max(1.0, equityCurve[rIdx - 1].navVnd);
      rets.push((equityCurve[rIdx].navVnd - prevN) / prevN);
    }
    var meanRet = 0.0;
    for (var mIdx = 0; mIdx < rets.length; mIdx++) meanRet += rets[mIdx];
    meanRet = rets.length > 0 ? meanRet / rets.length : 0.0;
    var sdRet = roundStdDev(rets);
    var sharpe = sdRet > 1e-10 ? (meanRet / sdRet) * Math.sqrt(252.0) : 0.0;
    var totalRetPct = (finalNav / initialCap - 1.0) * 100.0;
    var sells = tradeLog.filter(function (t) {
      return t.side === "SELL";
    });
    var wins = sells.filter(function (t) {
      return t.pnlVnd > 0;
    }).length;

    return {
      finalNavVnd: Math.round(finalNav),
      cashVnd: Math.round(cashVnd),
      realizedPnlVnd: Math.round(realizedPnlVnd),
      totalReturnPct: Math.round(totalRetPct * 100) / 100,
      netSharpe: Math.round(sharpe * 1000) / 1000,
      maxDrawdownPct: Math.round(maxDrawdown * 10000) / 100,
      winRatePct: sells.length > 0 ? Math.round((wins / sells.length) * 10000) / 100 : 0.0,
      tradesClosed: sells.length,
      eventCounts: eventCounts,
      equityCurve: equityCurve,
      tradeLog: tradeLog
    };
  }

  /**
   * Single-Stock Interactive In-Browser Backtest Lab Runner (< 50ms).
   * Generates strictly causal breakout/reversion bracket tickets on real OHLCV candles.
   */
  function runBacktest(symbol, candles, params) {
    params = params || {};
    var t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    var startDate = params.startDate || "2019-01-01";
    var endDate = params.endDate || "2099-12-31";
    var filtered = candles.filter(function (c) {
      return c.time >= startDate && c.time <= endDate;
    });
    if (filtered.length < 25) {
      return {
        error: "Insufficient candles in selected range",
        elapsedMs: 0,
        finalNavVnd: Number(params.initialCapitalVnd || 1000000000),
        totalReturnPct: 0,
        netSharpe: 0,
        maxDrawdownPct: 0,
        winRatePct: 0,
        tradesClosed: 0,
        eventCounts: {},
        equityCurve: [],
        tradeLog: []
      };
    }

    var entryLowPct = Number(params.entryLowPct !== undefined ? params.entryLowPct : 0.004);
    var entryHighPct = Number(params.entryHighPct !== undefined ? params.entryHighPct : 0.003);
    var tp1Pct = Number(params.tp1Pct !== undefined ? params.tp1Pct : 0.014);
    var tp2Pct = Number(params.tp2Pct !== undefined ? params.tp2Pct : 0.026);
    var slPct = Number(params.slPct !== undefined ? params.slPct : 0.012);
    var trailingPct = Number(params.trailingPct !== undefined ? params.trailingPct : 0.010);
    var intradaySameDay = params.intradaySameDay !== undefined ? Boolean(params.intradaySameDay) : true;

    var tradingDays = [];
    var prevPending = [];
    var sum20Close = 0.0;
    var sum20Val = 0.0;
    for (var i = 0; i < filtered.length; i++) {
      var c = filtered[i];
      sum20Close += c.close;
      sum20Val += c.close * Math.max(1000, c.volume || 500000);
      if (i >= 20) {
        sum20Close -= filtered[i - 20].close;
        sum20Val -= filtered[i - 20].close * Math.max(1000, filtered[i - 20].volume || 500000);
      }
      var ma20 = sum20Close / Math.min(20, i + 1);
      var adv20d = Math.max(1e9, sum20Val / Math.min(20, i + 1));

      var barsMap = {};
      barsMap[symbol] = {
        symbol: symbol,
        exchange: symbol === "VNINDEX" ? "HOSE" : "HOSE",
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
        ceiling: c.ceiling || roundHoseTick(c.close * 1.07),
        floor: c.floor || roundHoseTick(c.close * 0.93),
        adv20d: adv20d,
        hitCeiling: c.ceiling ? c.close >= c.ceiling * 0.998 : false,
        hitFloor: c.floor ? c.close <= c.floor * 1.002 : false,
        isHalted: false
      };

      tradingDays.push({
        date: c.time,
        barsBySymbol: barsMap,
        pendingTickets: prevPending
      });

      // Emit strictly causal t-close Bracket Signal if trend/pullback aligns (MA5 >= MA20 * 0.992)
      prevPending = [];
      if (i >= 20 && c.close >= ma20 * 0.992) {
        var eLow = roundHoseTick(c.close * (1.0 - entryLowPct));
        var eHigh = roundHoseTick(c.close * (1.0 + entryHighPct));
        var tp1 = roundHoseTick(c.close * (1.0 + tp1Pct));
        var tp2 = roundHoseTick(Math.max(tp1 * 1.008, c.close * (1.0 + tp2Pct)));
        var tp3 = roundHoseTick(Math.min(c.ceiling || c.close * 1.068, tp2 + Math.max(50.0, tp2 - tp1)));
        var sl = roundHoseTick(c.close * (1.0 - slPct));
        prevPending.push({
          symbol: symbol,
          action: "BUY_BRACKET",
          entryLow: eLow,
          entryHigh: eHigh,
          tp1Price: tp1,
          tp2Price: tp2,
          tp3Price: tp3,
          stopLossPrice: sl,
          trailingStopPct: trailingPct,
          positionSizeShares: 0
        });
      }
    }

    var res = simulateTicketsSeries(tradingDays, {
      initialCapitalVnd: Number(params.initialCapitalVnd || 1000000000.0),
      maxPositions: 1,
      commBps: Number(params.commBps !== undefined ? params.commBps : 15.0),
      sellTaxBps: Number(params.sellTaxBps !== undefined ? params.sellTaxBps : 10.0),
      intradaySameDay: intradaySameDay,
      enforceT25: params.enforceT25 !== undefined ? Boolean(params.enforceT25) : !intradaySameDay,
      maxAdvParticipation: 0.20
    });
    var t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
    res.elapsedMs = Math.round((t1 - t0) * 100) / 100;
    return res;
  }

  return {
    roundHoseTick: roundHoseTick,
    oneWayCostBps: oneWayCostBps,
    simulateTicketsSeries: simulateTicketsSeries,
    runBacktest: runBacktest
  };
});
