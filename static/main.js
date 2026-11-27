let total = 0, real = 0, fake = 0;

async function analyze() {
  let text = document.getElementById("news").value;

  let res = await fetch("/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({text})
  });

  let data = await res.json();

  document.getElementById("result").innerText = "Result: " + data.result;
  document.getElementById("confidence").innerText =
      "Confidence: " + data.confidence + "%";

  // Update stats
  total++;
  if (data.result === "REAL") real++;
  else fake++;

  document.getElementById("total").innerText = total;
  document.getElementById("real").innerText = real;
  document.getElementById("fake").innerText = fake;

  let acc = ((real / total) * 100).toFixed(2);
  document.getElementById("accuracy").innerText = acc + "%";

  // Add to history
  let row = `
    <tr>
      <td>${text.substring(0,50)}...</td>
      <td>${data.result}</td>
      <td>${data.confidence}%</td>
    </tr>
  `;
  document.getElementById("history").innerHTML += row;

  updateChart();
}

function updateChart() {
  new Chart(document.getElementById("chart"), {
    type: 'doughnut',
    data: {
      labels: ["Real", "Fake"],
      datasets: [{
        data: [real, fake],
        backgroundColor: ["green", "red"]
      }]
    }
  });
}