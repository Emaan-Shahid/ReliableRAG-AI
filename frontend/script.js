const API =
"http://127.0.0.1:8000";



async function askQuestion(){


    const question =
    document.getElementById("question").value;


    if(question.length < 3){

        alert("Enter a question");

        return;

    }



    document
    .getElementById("loading")
    .classList
    .remove("hidden");



    document
    .getElementById("result")
    .classList
    .add("hidden");




    try {


        const response =
        await fetch(
            `${API}/query`,
            {

                method:"POST",

                headers:{
                    "Content-Type":
                    "application/json"
                },


                body:JSON.stringify({

                    question:question,

                    top_k:5,

                    mode:"reliable",

                    generate:true

                })

            }

        );



        const data =
        await response.json();



        showResult(data);



    }

    catch(error){

        alert(
            "Backend not running"
        );

        console.log(error);

    }



    document
    .getElementById("loading")
    .classList
    .add("hidden");



}



function showResult(data){



    document
    .getElementById("result")
    .classList
    .remove("hidden");




    document
    .getElementById("answer")
    .innerText =
    data.answer || 
    "No answer generated";




    document
    .getElementById("report")
    .innerText =
    data.citation_report;



    const sources =
    document.getElementById("sources");

    sources.innerHTML="";



    data.sources.forEach(
        source=>{


        const div =
        document.createElement("div");


        div.className="source";


        div.innerHTML=`

        <h3>
        ${source.technology}
        </h3>


        <p>
        Version:
        <span class="version">
        ${source.version}
        </span>
        </p>


        <p>
        Source:
        ${source.source}
        </p>


        <p>
        Similarity:
        ${source.similarity}
        </p>


        <p>
        Reliability:
        ${source.reliability_score}
        </p>


        `;


        sources.appendChild(div);


        }

    );



}